"""One generation interface over vLLM or Hugging Face transformers: chat template, thinking off,
greedy decoding. vLLM is used when installed (`backend="auto"`); it is several times faster on
long prompts. Prompts longer than the context window are cut from the middle, so the
instructions at the start and the question at the end survive; `truncated` counts them.
"""
from functools import lru_cache
import re
import sys

THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def commit(name, revision=None):
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(name, revision=revision).sha
    except Exception:  # offline or a local path: the revision argument is all we know
        return revision


class Embedder:
    """Dense text vectors (unit length, as a float32 tensor). Pooling is the [CLS] state (BGE-M3's
    dense retrieval) or the last token (decoder embedders such as Qwen3-Embedding, whose model card
    pools the last token with left padding and puts an instruction before queries only — callers
    add that prefix). Texts longer than `max_length` tokens are cut at the end."""

    def __init__(self, model="BAAI/bge-m3", revision=None, batch_size=32, max_length=2048, device="cuda",
                 pooling="cls"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"torch {torch.__version__} (CUDA build {torch.version.cuda}) sees no GPU")
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision,
                                                       **({"padding_side": "left"} if pooling == "last" else {}))
        self.pooling = pooling
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model, revision=revision, dtype=dtype).to(device).eval()
        self.batch_size, self.max_length, self.device = batch_size, max_length, device
        self.name, self.commit = model, commit(model, revision)

    def __call__(self, texts, bar=None):
        import torch
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths, little padding
        out = [None] * len(texts)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                ids = order[start:start + self.batch_size]
                batch = self.tokenizer([texts[i] for i in ids], padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt").to(self.device)
                states = self.model(**batch).last_hidden_state
                if self.pooling == "cls":
                    vectors = states[:, 0].float()
                else:  # last real token, wherever padding went
                    last = batch["attention_mask"].sum(1) - 1
                    if self.tokenizer.padding_side == "left":
                        last = torch.full_like(last, states.shape[1] - 1)
                    vectors = states[torch.arange(states.shape[0], device=states.device), last].float()
                for i, v in zip(ids, torch.nn.functional.normalize(vectors, dim=-1).cpu(), strict=True):
                    out[i] = v
                if bar is not None:
                    bar.update(len(ids))
        return torch.stack(out) if out else torch.zeros(0, self.model.config.hidden_size)


class Generator:
    """`adapter`: a PEFT LoRA folder applied on top of `model` (vLLM LoRARequest, or PeftModel on HF)."""

    def __init__(self, model, revision=None, backend="auto", max_model_len=32768, device=None,
                 batch_tokens=65536, batch_size=16, seed=0, adapter=None, max_lora_rank=64):
        self.name, self.revision, self.max_model_len = model, revision, max_model_len
        self.batch_tokens, self.batch_size, self.truncated = batch_tokens, batch_size, 0
        self.adapter, self.lora = (str(adapter) if adapter else None), None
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
            lora = {"enable_lora": True, "max_lora_rank": max_lora_rank} if self.adapter else {}
            self.llm = LLM(model=model, revision=revision, max_model_len=max_model_len,
                           gpu_memory_utilization=0.88, enable_prefix_caching=True, seed=seed, **lora)
            self.tokenizer = self.llm.get_tokenizer()
            if self.adapter:
                from vllm.lora.request import LoRARequest
                self.lora = LoRARequest("adapter", 1, self.adapter)
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            torch.manual_seed(seed)
            self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="left")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            if device is None and not torch.cuda.is_available():
                raise RuntimeError(f"torch {torch.__version__} (CUDA build {torch.version.cuda}) sees no GPU; "
                                   "check the driver against the CUDA build, or pass device='cpu' on purpose")
            self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16)
            if self.adapter:
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(self.model, self.adapter)
            self.model.to(device or "cuda").eval()
        self.commit = commit(model, revision)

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

    def __call__(self, prompts, max_new_tokens, bar=None, chunk=512):
        """Greedy replies; a tqdm `bar` advances by one per prompt as chunks of prompts finish."""
        texts = [self._render(p, max_new_tokens) for p in prompts]
        if self.backend != "vllm":
            return self._hf(texts, max_new_tokens, bar)
        from vllm import SamplingParams
        params, replies = SamplingParams(temperature=0, max_tokens=max_new_tokens), []
        for start in range(0, len(texts), chunk):  # chunks only so that progress shows; vLLM batches inside
            outs = self.llm.generate(texts[start:start + chunk], params, use_tqdm=False,
                                     **({"lora_request": self.lora} if self.lora else {}))
            replies += [THINK.sub("", o.outputs[0].text).strip() for o in outs]
            if bar is not None:
                bar.update(len(outs))
        return replies

    def sample(self, prompts, max_new_tokens, n, temperature, seed=0, bar=None, chunk=256):
        """n sampled replies per prompt (a list of n texts each); vLLM seeds every request."""
        texts = [self._render(p, max_new_tokens) for p in prompts]
        if self.backend != "vllm":
            return self._hf(texts, max_new_tokens, bar, n=n, temperature=temperature)
        from vllm import SamplingParams
        params, replies = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_new_tokens,
                                         seed=seed), []
        for start in range(0, len(texts), chunk):
            outs = self.llm.generate(texts[start:start + chunk], params, use_tqdm=False,
                                     **({"lora_request": self.lora} if self.lora else {}))
            replies += [[THINK.sub("", o.text).strip() for o in r.outputs] for r in outs]
            if bar is not None:
                bar.update(len(outs))
        return replies

    def _hf(self, texts, max_new_tokens, bar=None, n=None, temperature=None):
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
            sampling = {"do_sample": True, "temperature": temperature, "num_return_sequences": n} if n else {"do_sample": False}
            with torch.inference_mode():
                out = self.model.generate(**batch, max_new_tokens=max_new_tokens,
                                          pad_token_id=self.tokenizer.pad_token_id, **sampling)
            decoded = self.tokenizer.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
            decoded = [THINK.sub("", t).strip() for t in decoded]
            if n:  # num_return_sequences keeps each prompt's samples together
                decoded = [decoded[j * n:(j + 1) * n] for j in range(len(batch_ids))]
            for i, text in zip(batch_ids, decoded, strict=True):
                outputs[i] = text
            if bar is not None:
                bar.update(len(batch_ids))
            start = end
        return outputs
