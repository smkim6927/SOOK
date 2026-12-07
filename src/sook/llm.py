"""One generation interface over vLLM or Hugging Face transformers: chat template, thinking off,
greedy decoding. vLLM is used when installed (`backend="auto"`); it is several times faster on
long prompts. Prompts longer than the context window are cut from the middle, so the
instructions at the start and the question at the end survive; `truncated` counts them.
"""
from functools import lru_cache
import re
import sys

THINK = re.compile(r"<think>.*?</think>\s*", re.S)


class Generator:
    def __init__(self, model, revision=None, backend="auto", max_model_len=32768, device=None,
                 batch_tokens=65536, batch_size=16):
        self.name, self.revision, self.max_model_len = model, revision, max_model_len
        self.batch_tokens, self.batch_size, self.truncated = batch_tokens, batch_size, 0
        if backend == "auto":
            try:
                from vllm import LLM  # noqa: F401  (importing the package alone can succeed and LLM fail)
                backend = "vllm"
            except Exception as exc:  # a broken vLLM install raises more than ImportError
                print(f"vLLM unavailable ({type(exc).__name__}: {exc}); using transformers", file=sys.stderr)
                backend = "hf"
        self.backend = backend
        if backend == "vllm":
            from vllm import LLM
            self.llm = LLM(model=model, revision=revision, max_model_len=max_model_len,
                           gpu_memory_utilization=0.88, enable_prefix_caching=True, seed=0)
            self.tokenizer = self.llm.get_tokenizer()
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="left")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            if device is None and not torch.cuda.is_available():
                raise RuntimeError(f"torch {torch.__version__} (CUDA build {torch.version.cuda}) sees no GPU; "
                                   "check the driver against the CUDA build, or pass device='cpu' on purpose")
            self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16)
            self.model.to(device or "cuda").eval()
        self.commit = self._commit()

    def _commit(self):
        try:
            from huggingface_hub import HfApi
            return HfApi().model_info(self.name, revision=self.revision).sha
        except Exception:  # offline or a local path: the revision argument is all we know
            return self.revision

    @lru_cache(maxsize=500_000)  # noqa: B019 (one generator per process)
    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _render(self, prompt, max_new_tokens):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        room = self.max_model_len - max_new_tokens - 64  # the chat template's own tokens
        if len(ids) > room:
            self.truncated += 1
            head = room // 4
            prompt = (self.tokenizer.decode(ids[:head]) + "\n[...]\n"
                      + self.tokenizer.decode(ids[len(ids) - (room - head):]))
        return self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    def __call__(self, prompts, max_new_tokens):
        texts = [self._render(p, max_new_tokens) for p in prompts]
        if self.backend == "vllm":
            from vllm import SamplingParams
            outs = self.llm.generate(texts, SamplingParams(temperature=0, max_tokens=max_new_tokens), use_tqdm=False)
            return [THINK.sub("", o.outputs[0].text).strip() for o in outs]
        return self._hf(texts, max_new_tokens)

    def _hf(self, texts, max_new_tokens):
        import torch
        lengths = [len(self.tokenizer.encode(t, add_special_tokens=False)) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: -lengths[i])
        outputs = [None] * len(texts)
        start = 0
        while start < len(order):
            end = start + 1  # longest first, so the first item of a batch sets its width
            while (end < len(order) and end - start < self.batch_size
                   and (end - start + 1) * (lengths[order[start]] + max_new_tokens) <= self.batch_tokens):
                end += 1
            batch_ids = order[start:end]
            batch = self.tokenizer([texts[i] for i in batch_ids], return_tensors="pt", padding=True,
                                   add_special_tokens=False).to(self.model.device)
            with torch.inference_mode():
                out = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tokenizer.pad_token_id)
            decoded = self.tokenizer.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
            for i, text in zip(batch_ids, decoded, strict=True):
                outputs[i] = THINK.sub("", text).strip()
            start = end
        return outputs
