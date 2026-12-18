"""JustGRPO on SOOK-Real (sook.lm.dllm, scripts/justgrpo_sook.py): rows, rewards, the loop on a small CPU model,
and decoding. The loop and decoding tests need JustGRPO's code at sook.lm.dllm.REPO (SOOK_DLLM_REPO)."""
import importlib.util
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from sook.lm import dllm
from sook.lm import real as R
from sook.lm import view as V

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data/processed/real"
HAVE_REAL = (REAL / "tenure/train.jsonl").exists() and (REAL / "multi_tenure/train.jsonl").exists()
HAVE_REPO = (dllm.REPO / "grpo.py").exists()
try:
    import peft  # noqa: F401
    import torch
    from torch import nn
except ImportError:
    torch = None


@unittest.skipUnless(HAVE_REAL, "no SOOK-Real tenure files here")
class RowTests(unittest.TestCase):
    def test_build_and_rewards(self):
        with TemporaryDirectory() as tmp:
            m = dllm.build(REAL, Path(tmp), ("rt", "mt"), families=3, seed=1)
            ans = [json.loads(x) for x in (Path(tmp) / "ans.jsonl").read_text().splitlines()]
            view = [json.loads(x) for x in (Path(tmp) / "view.jsonl").read_text().splitlines()]
        self.assertEqual(len(ans), 24)  # 3 families x 4 cells x 2 kinds
        self.assertEqual(m["files"]["view"], {"rows": 36, "scope": 12})  # cells with a cutoff add a scope row
        self.assertEqual({r["id"] for r in ans}, {r["id"] for r in view if r["kind"] == "answer"})
        cases = {**R.load_inputs("rt-train", REAL), **R.load_inputs("mt-train", REAL)}
        for r in view:
            c = cases[r["id"].split("#")[0]]
            if r["kind"] == "scope":
                self.assertEqual(r["prompt"], V.scope_prompt(c, style="rule"))
                right = json.dumps(R.scope_rule(c))
                self.assertEqual(dllm.reward(r, f"Scope: {right}"), 1.0)
                self.assertEqual(dllm.reward(r, '{"until": "1066", "by": "start", "through": true}'), -1.0)
            elif c["cutoff"] is not None:
                self.assertEqual(r["prompt"], V.view_prompt(c, V.late_records(c), keep_cutoff=True))
                self.assertFalse(any(f"{i}:" in r["prompt"] for i in V.late_records(c)))
        row = next(r for r in ans if len(r["gold"]) == 4)  # a multi_tenure case
        gold = json.dumps({"versions": row["gold"], "decisions": {}})
        self.assertEqual(dllm.reward(row, "The answer: " + gold), 1.0)
        half = dict(row["gold"], **{k: "x" for k in list(row["gold"])[:2]})
        self.assertEqual(dllm.reward(row, json.dumps({"versions": half})), 0.0)
        self.assertEqual(dllm.reward(row, "no json"), -1.0)


if torch is not None:
    class Tiny(nn.Module):
        """A masked predictor over LLaDA's ids: positions mix through a mean (bidirectional), q_proj takes LoRA."""

        def __init__(self, vocab=126400, dim=16):
            super().__init__()
            self.embed, self.q_proj, self.head = nn.Embedding(vocab, dim), nn.Linear(dim, dim), nn.Linear(dim, vocab)
            self.config = SimpleNamespace(model_type="tiny", to_dict=lambda: {"model_type": "tiny"},
                                          use_return_dict=True, tie_word_embeddings=False)

        def forward(self, input_ids=None, **_):
            h = self.embed(input_ids)
            return SimpleNamespace(logits=self.head(h + self.q_proj(h).mean(1, keepdim=True)))

        def prepare_inputs_for_generation(self, *a, **k):
            return {}

    class Tok:
        eos_token_id, unk_token_id, pad_token_id = 1, None, 0

        def convert_tokens_to_ids(self, t):
            return {"<|eot_id|>": 2}.get(t)

        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **_):
            one = lambda m: "U:" + m[-1]["content"][-24:] + "\nA:"  # noqa: E731
            return [one(m) for m in msgs] if isinstance(msgs[0], list) else one(msgs)

        def __call__(self, texts, return_tensors=None, padding=False):
            single = isinstance(texts, str)
            ids = [[10 + ord(ch) % 90 for ch in t] for t in ([texts] if single else texts)]
            if return_tensors == "pt":
                return {"input_ids": torch.tensor(ids)}
            return {"input_ids": ids[0] if single else ids}

        def batch_decode(self, rows, skip_special_tokens=True):
            return ["".join(chr(22 + int(i)) if 10 <= int(i) < 100 else "" for i in row) for row in rows]


@unittest.skipUnless(torch is not None and HAVE_REPO and HAVE_REAL, "needs torch, peft and JustGRPO's code")
class LoopTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("justgrpo_sook", ROOT / "scripts" / "justgrpo_sook.py")
        self.J = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.J)
        self.real_reward = dllm.reward
        rng = Random(0)
        flip = iter(rng.choice([-1.0, 1.0]) for _ in range(10**6))
        dllm.reward = lambda row, text: next(flip)  # rewards that differ within a group, so advantages are not 0

    def tearDown(self):
        dllm.reward = self.real_reward

    def test_loop_pilot_and_decoding(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            dllm.build(REAL, tmp / "data", ("rt",), families=2, seed=1)
            for loss in ("until-end", "all"):
                cfg = self.J.Config(condition="view", output=str(tmp / f"run-{loss}"), data=str(tmp / "data"),
                                    total_steps=3, grad_accum=2, generations=4, gen_length=8, lora_r=4,
                                    lora_alpha=8, save_every=2, loss_positions=loss)
                torch.manual_seed(0)
                config = self.J.train(cfg, model=Tiny(), tokenizer=Tok(), device="cpu")
                log = [json.loads(x) for x in (tmp / f"run-{loss}" / "log.jsonl").read_text().splitlines()]
                self.assertEqual([e["step"] for e in log], [1, 2, 3])
                self.assertTrue(all(abs(e["reward"]) <= 1 and e["grad_norm"] == e["grad_norm"] for e in log))
                self.assertTrue(any(e["valid"] > 0 and e["grad_norm"] > 0 for e in log))
                self.assertEqual(config["objective"], {"infer": "view-rule", "keep_cutoff": True})
                self.assertTrue((tmp / f"run-{loss}" / "adapter" / "adapter_config.json").exists())
                self.assertTrue((tmp / f"run-{loss}" / "done").exists())
                if loss == "all":
                    self.assertTrue(all(p == [8, 8] for p in (e["loss_positions"] for e in log)))
            pilot = self.J.train(self.J.Config(condition="ans", output=str(tmp / "pilot"), data=str(tmp / "data"),
                                               generations=2, gen_length=8, lora_r=4, pilot=True),
                                 model=Tiny(), tokenizer=Tok(), device="cpu")
            self.assertGreater(pilot["estimate_hours"], 0)
            self.assertFalse((tmp / "pilot" / "done").exists())
        # the end token stops the per-token loss: a completion [5, 1, 1] has two positions
        acc = SimpleNamespace(gather=lambda t: t, backward=lambda loss: loss.backward())
        model = Tiny()
        inputs = {"advantages": torch.tensor([1.0, -1.0]), "prompt_len": 3,
                  "generated_ids": torch.tensor([[11, 12, 13, 5, 1, 1], [11, 12, 13, 6, 7, 8]])}
        self.assertEqual(self.J.loss_until_end(model, inputs, torch.tensor(2), acc, 3, {1}), 3)
        inputs["generated_ids"] = torch.tensor([[11, 12, 13, 5, 1, 1], [11, 12, 13, 6, 2, 1]])
        self.assertEqual(self.J.loss_until_end(model, inputs, torch.tensor(2), acc, 3, {1, 2}), 2)

    def test_decoding(self):
        generate = dllm.load_generate()
        out = dllm.replies(Tiny().eval(), Tok(), ["U:hello\nA:", "U:a longer prompt\nA:"], 8, generate)
        self.assertEqual(len(out), 2)
        self.assertTrue(all(isinstance(t, str) for t in out))


if __name__ == "__main__":
    unittest.main()
