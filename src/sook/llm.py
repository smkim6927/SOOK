"""One generation interface over vLLM or Hugging Face transformers: chat template, thinking off,
greedy decoding. vLLM is used when installed (`backend="auto"`); it is several times faster on
long prompts. Prompts longer than the context window are cut from the middle, so the
instructions at the start and the question at the end survive; `truncated` counts them.

`backend="openrouter"` sends each prompt as one user message to an untrained API model through
OpenRouter's OpenAI-compatible endpoint (temperature 0, no truncation; the provider applies its own
chat template). The key comes from the OPENROUTER_API_KEY environment variable and is never written
anywhere; `api_extra` is merged into every request body (e.g. {"reasoning": {"enabled": false}}).
OPENROUTER_WORKERS (default 16) sets the parallel requests; `usage` sums tokens and cost.
"""
from functools import lru_cache
import json
import os
import random
import re
import sys
import threading
import time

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
                 batch_tokens=65536, batch_size=16, seed=0, adapter=None, max_lora_rank=64, api_extra=None):
        self.name, self.revision, self.max_model_len = model, revision, max_model_len
        self.batch_tokens, self.batch_size, self.truncated = batch_tokens, batch_size, 0
        self.adapter, self.lora = (str(adapter) if adapter else None), None
        if backend == "openrouter":
            if adapter:
                raise ValueError("an API model takes no adapter")
            self.backend, self.commit, self.api_extra = backend, None, dict(api_extra or {})
            self.api_key = os.environ.get("OPENROUTER_API_KEY")
            if not self.api_key:
                raise RuntimeError("set OPENROUTER_API_KEY in the environment (not in a file under the repo)")
            base = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
            self.api_url, self.workers = base + "/chat/completions", int(os.environ.get("OPENROUTER_WORKERS", "16"))
            self.usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "retries": 0}
            return
        if backend == "llada":  # a masked-diffusion LM with LLaDA's sampler (sook.lm.dllm; docs/53)
            import torch
            from transformers import AutoModel, AutoTokenizer
            from sook.lm import dllm
            torch.manual_seed(seed)
            self.backend, self.diffuse = backend, dllm.load_generate()
            self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=True)
            net = AutoModel.from_pretrained(model, revision=revision, trust_remote_code=True, torch_dtype=torch.bfloat16)
            if self.adapter:
                from peft import PeftModel
                net = PeftModel.from_pretrained(net, self.adapter)
            self.model = net.to(device or "cuda").eval()
            self.commit = commit(model, revision)
            return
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
        if self.backend == "openrouter":
            return self._api(prompts, max_new_tokens, bar)
        texts = [self._render(p, max_new_tokens) for p in prompts]
        if self.backend == "llada":
            from sook.lm import dllm
            return dllm.replies(self.model, self.tokenizer, texts, max_new_tokens, self.diffuse, bar)
        if self.backend != "vllm":
            return self._hf(texts, max_new_tokens, bar)
        from vllm import SamplingParams
        return [r[0] for r in self._vllm(texts, SamplingParams(temperature=0, max_tokens=max_new_tokens), bar, chunk)]

    def sample(self, prompts, max_new_tokens, n, temperature, seed=0, bar=None, chunk=256):
        """n sampled replies per prompt (a list of n texts each); vLLM seeds every request."""
        if self.backend in ("openrouter", "llada"):
            raise NotImplementedError("sampling is only used for own drafts of local AR adapters")
        texts = [self._render(p, max_new_tokens) for p in prompts]
        if self.backend != "vllm":
            return self._hf(texts, max_new_tokens, bar, n=n, temperature=temperature)
        from vllm import SamplingParams
        params = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_new_tokens, seed=seed)
        return self._vllm(texts, params, bar, chunk)

    def _api(self, prompts, max_new_tokens, bar=None):
        """One request per prompt, in parallel; raises when a request still fails after the retries, so
        callers that save replies chunk by chunk lose at most the current chunk."""
        from concurrent.futures import ThreadPoolExecutor
        lock = threading.Lock()

        def one(prompt):
            body = {"model": self.name, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                    "max_tokens": max_new_tokens, "usage": {"include": True}, **self.api_extra}
            text, usage, retries = self._post(body)
            with lock:
                self.usage["requests"] += 1
                self.usage["retries"] += retries
                self.usage["prompt_tokens"] += usage.get("prompt_tokens") or 0
                self.usage["completion_tokens"] += usage.get("completion_tokens") or 0
                self.usage["cost"] += float(usage.get("cost") or 0)
                if bar is not None:
                    bar.update(1)
            return THINK.sub("", text).strip()

        with ThreadPoolExecutor(max(1, self.workers)) as pool:
            return list(pool.map(one, prompts))

    def _post(self, body, tries=8, timeout=600):
        """(reply text, usage, retries). Rate limits, server errors, timeouts and provider errors are
        retried with backoff; a request the API rejects (bad model id, no credit, bad key) raises at once."""
        import urllib.error
        import urllib.request
        data = json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        problem = None
        for attempt in range(tries):
            try:
                req = urllib.request.Request(self.api_url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    out = json.loads(r.read())
                choices = out.get("choices") or []
                if choices and choices[0].get("message") is not None and "error" not in out:
                    return choices[0]["message"].get("content") or "", out.get("usage") or {}, attempt
                problem = str(out.get("error") or out)[:300]
            except urllib.error.HTTPError as exc:
                problem = f"HTTP {exc.code}: {exc.read()[:300]!r}"
                if exc.code in (400, 401, 402, 403, 404):
                    raise RuntimeError(f"OpenRouter rejected the request for {self.name}: {problem}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as exc:
                problem = f"{type(exc).__name__}: {exc}"
            time.sleep(min(60.0, 2 ** attempt) + random.random())
        raise RuntimeError(f"OpenRouter failed {tries} times for {self.name}: {problem}")

    def _vllm(self, texts, params, bar, chunk):
        """All replies of every rendered prompt (chunks only so that progress shows; vLLM batches inside)."""
        replies = []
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
