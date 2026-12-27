from contextlib import closing, nullcontext
from traceback import format_tb

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from engine.block_cache import BlockCache
from engine.kv_cache_manager import KVCacheManager
from engine.request import GenerationRequest, RequestState


class ModelRunner:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.model_name = model_name
        self.device = device
        self.dtype = dtype

        print(f"Loading tokenizer for {self.model_name}...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        print(f"Loading model on {self.device}...")

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=self.dtype,
        )

        self.model.to(self.device)
        self.model.eval()

        print("Model loaded successfully.")

    def tokenize(self, prompt: str):
        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )

        inputs = inputs.to(self.device)

        return inputs

    @torch.inference_mode()
    def generate_uncached(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        on_token=None,
    ) -> list[int]:

        inputs = self.tokenize(prompt)

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        prompt_length = input_ids.shape[1]

        if max_new_tokens < 0 or prompt_length + max_new_tokens > 1024:
            raise ValueError(
                "Output limit must be nonnegative and fit the 1024-token context."
            )

        eos_ids = self.model.generation_config.eos_token_id

        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]

        generated_ids = []

        for _ in range(max_new_tokens):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )

            next_id = outputs.logits[:, -1, :].argmax(
                dim=-1,
                keepdim=True,
            )

            del outputs

            token_id = next_id.item()

            generated_ids.append(token_id)

            if on_token is not None:
                on_token(token_id)

            if token_id in eos_ids:
                break

            input_ids = torch.cat(
                [input_ids, next_id],
                dim=1,
            )

            attention_mask = torch.cat(
                [attention_mask, torch.ones_like(next_id)],
                dim=1,
            )

        return generated_ids

    def prepare_request(self, prompt: str, max_new_tokens: int = 32) -> GenerationRequest:
        ids = self.tokenize(prompt)["input_ids"][0].tolist()
        return GenerationRequest(prompt, tuple(ids), max_new_tokens)

    @torch.inference_mode()
    def run_request(self, request: GenerationRequest, manager: KVCacheManager,
                    on_token=None) -> RequestState:
        """Try admission once. A waiting request can be retried by the worker."""
        with closing(self.request_tokens(request, manager, on_token)) as stream:
            for _ in stream:
                pass
        return request.state

    @torch.inference_mode()
    def request_tokens(self, request: GenerationRequest, manager: KVCacheManager,
                       on_token=None):
        """Single-worker iterator. Exhaust it or close it to release the reservation.

        Admission happens on first advance. A blocked request yields nothing and
        stays waiting. A suspended request retains its private cache between steps.
        """
        if not request.try_start(manager) or request.state == RequestState.COMPLETED:
            return

        try:
            # Single unpadded prompt: every position is valid.
            ids = torch.tensor([request.prompt_ids], dtype=torch.long, device=self.device)
            tokens = self._cached_tokens(
                ids, torch.ones_like(ids), request.max_new_tokens,
                cache=manager.allocate(request.request_id, self.model),
            )
            with closing(tokens):
                for token_id in tokens:
                    request.record_token(token_id)
                    if on_token is not None:
                        on_token(token_id)
                    yield token_id
                    if request.cancel_requested:
                        break
            if request.state == RequestState.RUNNING:
                request.complete()
        except GeneratorExit:
            # closing(tokens) has already stopped the decoder.
            request.cancel()
            request.complete()
            raise
        except Exception as error:
            # Saved model frames can retain KV tensors through PyTorch hooks.
            # Preserve the stack as text without keeping the decoder frames alive.
            error.add_note("Worker stack:\n" + "".join(format_tb(error.__traceback__)))
            error.__traceback__ = None
            if request.state == RequestState.RUNNING:
                request.fail(error)
            raise

    @torch.inference_mode()
    def generate_cached(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        on_token=None,
    ) -> list[int]:

        inputs = self.tokenize(prompt)

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        prompt_length = input_ids.shape[1]

        if max_new_tokens < 0 or prompt_length + max_new_tokens > 1024:
            raise ValueError(
                "Output limit must be nonnegative and fit the 1024-token context."
            )

        generated_ids = []
        with closing(self._cached_tokens(input_ids, attention_mask, max_new_tokens)) as tokens:
            for token_id in tokens:
                generated_ids.append(token_id)
                if on_token is not None:
                    on_token(token_id)
        return generated_ids

    def _cached_tokens(self, input_ids, attention_mask, max_new_tokens, cache=None):
        """Managed calls supply static or block storage. The baseline grows dynamically."""
        eos_ids = self.model.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]

        for _ in range(max_new_tokens):
            step = (cache.forward_step(input_ids.shape[1])
                    if isinstance(cache, BlockCache) else nullcontext())
            with step:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    cache=cache,
                    use_cache=True,
                )
                if cache is not None and outputs.cache is not cache:
                    raise RuntimeError("Model replaced the active KV cache")
            cache = outputs.cache

            next_id = outputs.logits[:, -1, :].argmax(
                dim=-1,
                keepdim=True,
            )

            del outputs

            token_id = next_id.item()

            yield token_id
            if token_id in eos_ids:
                break

            input_ids = next_id

            attention_mask = torch.cat(
                [attention_mask, torch.ones_like(next_id)],
                dim=1,
            )

    @torch.inference_mode()
    def generate_reference(
        self,
        prompt: str,
        max_new_tokens: int = 32,
    ) -> list[int]:

        inputs = self.tokenize(prompt)

        prompt_length = inputs["input_ids"].shape[1]

        if max_new_tokens < 0 or prompt_length + max_new_tokens > 1024:
            raise ValueError(
                "Output limit must be nonnegative and fit the 1024-token context."
            )

        if max_new_tokens == 0:
            return []

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
        )

        generated_ids = outputs[0, prompt_length:]

        return generated_ids.tolist()

if __name__ == "__main__":
    runner = ModelRunner()

    prompt = "What is the capital of France?"

    print("\n===== Correctness Validation =====")

    uncached_ids = runner.generate_uncached(
        prompt,
        max_new_tokens=32,
    )

    cached_ids = runner.generate_cached(
        prompt,
        max_new_tokens=32,
    )

    reference_ids = runner.generate_reference(
        prompt,
        max_new_tokens=32,
    )

    print("\n===== Token Comparison =====")

    print(f"Uncached:  {uncached_ids}")
    print(f"Cached:    {cached_ids}")
    print(f"Reference: {reference_ids}")

    print("\n===== Validation Results =====")

    print(f"Uncached vs Reference: {uncached_ids == reference_ids}")
    print(f"Cached vs Reference: {cached_ids == reference_ids}")
    print(f"Cached vs Uncached: {cached_ids == uncached_ids}")

    assert uncached_ids == reference_ids
    assert cached_ids == reference_ids

    print("\nAll correctness checks passed.")

    response = runner.tokenizer.decode(
        cached_ids,
        skip_special_tokens=True,
    )

    print(f"\nResponse: {response}")
