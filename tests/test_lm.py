"""LM training on SOOK-JTD: texts, objectives, rank matching, and every condition end to end on a tiny
random Qwen3 with a toy tokenizer (CPU, a few steps; skipped without torch, transformers and peft)."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from sook.lm import data as lmdata
from sook.lm import train as T

try:
    import torch
    import peft  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

ROOT = Path(__file__).resolve().parents[1]


def tiny_examples(n=6):
    """A few v2 and factorial examples with their pairs, built from freshly generated cases."""
    from benchmarks.joint_dependency import factorial, logic
    v2 = list(logic.generate_split("train", 2))
    fac = [c for i in range(2) for c in factorial.family("train", i)]
    ex = [lmdata.example(c, "v2") for c in v2] + [lmdata.example(c, "f") for c in fac]
    for e in ex:
        e["one_per_family"] = e["variant"] in ("original", "C00")
    pairs = lmdata.pairs_v2(v2, "v2") + lmdata.pairs_factorial(fac, "f")
    return ex, pairs


class TextTests(unittest.TestCase):
    def setUp(self):
        self.ex, self.pairs = tiny_examples()
        self.by = {e["id"]: e for e in self.ex}

    def test_instruction_and_targets(self):
        text = lmdata.instruction()
        self.assertIn("7. D1", text)
        self.assertIn("8. Impact", text)
        self.assertNotIn("Propagation", text)
        e = self.ex[0]
        self.assertEqual(json.loads(T.response(e, "answer")), e["answer"])
        body = json.loads(T.response(e, "impact"))
        self.assertEqual(list(body), ["impact", "versions", "decisions"])

    def test_overrides(self):
        for p in self.pairs:
            if not p["change"]:
                continue
            a, b = self.by[p["a"]], self.by[p["b"]]
            rej = json.loads(T.response(a, "answer", T.twin_override(a, b, p["change"])))
            self.assertEqual(rej, json.loads(T.response(b, "answer")))  # unchanged outputs agree across worlds
        for e in self.ex:
            for neg in e["negatives"]:
                over = T.preserve_override(e, neg, e["fields"])
                self.assertTrue(all(f in neg["outputs"] for f in over))

    def test_labels_and_keys(self):
        for e in self.ex:
            imp = e["impact"]
            for f, (corr, cut) in e["labels"].items():
                self.assertEqual(bool(corr), any(f in v for k, v in imp.items() if k != "cutoff"))
                self.assertEqual(bool(cut), f in imp.get("cutoff", ()))
            text = T.response(e, "impact")
            offsets = [(i, i + 1) for i in range(len(text))]  # one token per character
            for f, pos in zip(e["fields"], T.key_positions(text, offsets, e["fields"]), strict=True):
                self.assertEqual(text[pos - len(f) - 2:pos + 1], f'"{f}":')

    def test_factorial_pairs(self):
        kinds = [p["kind"] for p in self.pairs if p["a"].startswith("f:")]
        self.assertEqual(sorted(set(kinds)), ["R", "T"])
        for p in self.pairs:
            a, b = self.by[p["a"]], self.by[p["b"]]
            self.assertEqual(sorted(p["change"] + p["stay"]), sorted(a["fields"]))
            self.assertEqual(sorted(p["change"]), sorted(f for f in a["gold"] if a["gold"][f] != b["gold"][f]))


class EvaluateTests(unittest.TestCase):
    def test_score_split(self):
        from sook.lm import evaluate as E
        ex, pairs = tiny_examples()
        gold = {e["id"]: json.loads(T.response(e, "impact")) for e in ex}
        r = E.score_split(ex, pairs, gold)
        self.assertEqual((r["joint"], r["tcc"], r["revise"], r["preserve"], r["impact_exact"]), (1, 1, 1, 1, 1))
        self.assertEqual(r["pir"], 0)
        empty = E.score_split(ex, pairs, {})
        self.assertEqual((empty["joint"], empty["pir"], empty["unparsed"]), (0, 1, len(ex)))
        # a reader that answers world a's gold in both worlds keeps every pivotal prediction (PIR 1);
        # v2 pairs only, where each case is in one pair
        v2 = [p for p in pairs if p["a"].startswith("v2:")]
        copy = dict(gold)
        for p in v2:
            copy[p["b"]] = gold[p["a"]]
        r = E.score_split(ex, v2, copy)
        if any(p["change"] for p in v2):
            self.assertEqual(r["pir"], 1)
            self.assertLess(r["tcc"], 1)


    def test_rescore_uses_cache_only(self):
        from sook.lm import evaluate as E
        ex, pairs = tiny_examples()
        v2 = [e for e in ex if e["source"] == "v2"]
        ids = {e["id"] for e in v2}
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "eval" / "run-s1"
            data.mkdir()
            (data / "v2-test_iid.jsonl").write_text("".join(json.dumps(e) + "\n" for e in v2))
            (data / "pairs-v2-test_iid.jsonl").write_text(
                "".join(json.dumps(p) + "\n" for p in pairs if p["a"] in ids))
            by_prompt = {e["prompt"]: T.response(e, "answer") for e in v2}
            args = E.parse(["--data", str(data), "--splits", "v2-test_iid", "--output", str(out),
                            "--adapter", "runs/x/adapter"])
            E.run(args, generate=lambda prompts, *_, **__: [by_prompt[q] for q in prompts])
            first = json.loads((out / "summary.json").read_text())
            self.assertEqual(first["splits"]["v2-test_iid"]["joint"], 1)
            E.rescore(E.parse(["--data", str(data), "--splits", "v2-test_iid", "--rescore", str(out)]))
            self.assertEqual(json.loads((out / "summary.json").read_text()), first)
            (out / "v2-test_iid" / "replies.jsonl").write_text("")  # nothing cached: must not generate
            with self.assertRaises(RuntimeError):
                E.rescore(E.parse(["--data", str(data), "--splits", "v2-test_iid", "--rescore", str(out)]))


    def test_selective_repair(self):
        from sook.lm import cfr as C
        from sook.lm import evaluate as E
        ex, pairs = tiny_examples()
        v2 = [e for e in ex if e["source"] == "v2"]
        ids = {e["id"] for e in v2}
        by_prompt = {e["prompt"]: e for e in v2}
        bad = lambda v: ["not a label", -1] if isinstance(v, list) else "v999"  # noqa: E731

        def generate(prompts, *_, **__):
            out = []
            for q in prompts:
                base, _, rest = q.partition("\n\nDraft answer to re-check:")
                e = by_prompt[base]
                if rest:  # a repair: the gold answer
                    out.append(T.response(e, "answer"))
                else:  # a draft: the first output wrong and unsure, the rest right and sure
                    one = e["fields"][0]
                    conf = {f: 0.2 if f == one else 0.9 for f in e["fields"]}
                    out.append(T.response(e, "answer", {one: bad(e["gold"][one])}, confidence=conf))
            return out

        with tempfile.TemporaryDirectory() as tmp:
            data, run = Path(tmp) / "data", Path(tmp) / "runs" / "cfr-s1"
            data.mkdir()
            (run / "adapter").mkdir(parents=True)
            (run / "config.json").write_text(json.dumps({"objective": {"infer": "selective"}}))
            (data / "v2-test_iid.jsonl").write_text("".join(json.dumps(e) + "\n" for e in v2))
            (data / "pairs-v2-test_iid.jsonl").write_text(
                "".join(json.dumps(p) + "\n" for p in pairs if p["a"] in ids))
            out = Path(tmp) / "eval" / "cfr-s1"
            args = E.parse(["--data", str(data), "--splits", "v2-test_iid", "--output", str(out),
                            "--adapter", str(run / "adapter"), "--tau", "0.5", "0.95"])
            E.run(args, generate=generate)
            summary = json.loads((out / "summary.json").read_text())
            res = summary["splits"]["v2-test_iid"]
            self.assertEqual(summary["mode"], "selective")
            self.assertEqual((res["draft"]["joint"], res["joint"]), (0, 1))
            rep = res["repair"]
            self.assertEqual((rep["p"], rep["r"], rep["flag_recall"], rep["flag_precision"]), (0, 1, 1, 1))
            self.assertEqual(rep["b"], 0)  # the unflagged outputs were right and stayed right
            self.assertIsNone(rep["s"])  # no unflagged output was wrong
            self.assertEqual(rep["repaired"], len(v2))
            self.assertEqual(res["sweep"]["0.95"]["flag_rate"], 1)  # every output below 0.95
            self.assertAlmostEqual(res["calibration"]["accuracy"], C.calibration(
                [(0.2 if f == e["fields"][0] else 0.9, f != e["fields"][0]) for e in v2 for f in e["fields"]])["accuracy"])
            self.assertIn("| cfr-s1 | selective |", E.report_cfr([out]))
            E.rescore(E.parse(["--data", str(data), "--splits", "v2-test_iid", "--rescore", str(out)]))
            self.assertEqual(json.loads((out / "summary.json").read_text()), summary)


class RankTests(unittest.TestCase):
    def test_qwen3_8b(self):
        cfg = type("C", (), {"hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 36,
                             "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128})()
        self.assertEqual(T.lora_params_per_rank(cfg), 2_727_936)
        self.assertEqual(T.match_rank(cfg, 16), 17)
        self.assertGreaterEqual(17 * T.lora_params_per_rank(cfg), 16 * T.lora_params_per_rank(cfg) + T.head_params(4096))


@unittest.skipUnless(HAVE_TORCH, "torch, transformers and peft are needed")
class ObjectiveTests(unittest.TestCase):
    def test_identities(self):
        from sook.lm import objectives as O
        u1, u2 = torch.tensor(5.0), torch.tensor(-1.0)
        self.assertLessEqual(O.twinpo(u1, u2).item(), O.per_world_dpo(u1, u2).item())  # TwinPO relaxes per-world DPO
        self.assertLess(O.twinpo(u1, u2).item(), 0.02)  # compensation: the wrong world barely costs
        self.assertGreater(O.per_world_dpo(u1, u2).item(), 1.0)
        pol = {("x", "y"): torch.tensor(-1.0), ("x", "y'"): torch.tensor(-3.0),
               ("x'", "y'"): torch.tensor(-2.0), ("x'", "y"): torch.tensor(-2.5)}
        ref = {k: torch.tensor(-2.0) for k in pol}
        a, b = O.twin_margins(pol, ref, 0.5)
        self.assertAlmostEqual(a.item(), 0.5 * 2.0)
        self.assertAlmostEqual(b.item(), 0.5 * 0.5)
        self.assertAlmostEqual(O.twinipo(a, b, 0.5, 0.1).item(), (2.5 - 5) ** 2)
        self.assertEqual(O.group_advantages(torch.tensor([1.0, 1.0])).abs().sum().item(), 0)
        logits = torch.zeros(1, 3, 4)
        labels = torch.tensor([[-100, 1, 2]])
        self.assertAlmostEqual(O.seq_logp(logits, labels).item(), 2 * math.log(1 / 4), places=5)


def tiny_model(folder, texts):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=400, special_tokens=special,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   model_input_names=["input_ids", "attention_mask"])  # as Qwen3
    fast.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                          "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    fast.save_pretrained(folder)
    cfg = Qwen3Config(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=8192,
                      eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id, tie_word_embeddings=True)
    torch.manual_seed(0)
    Qwen3ForCausalLM(cfg).save_pretrained(folder)


@unittest.skipUnless(HAVE_TORCH, "torch, transformers and peft are needed")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        ex, pairs = tiny_examples()
        for e in ex:  # short prompts keep the toy model fast
            e["prompt"] = e["prompt"][-400:]
        cls.data = root / "lm"
        cls.data.mkdir()
        (cls.data / "train.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ex))
        (cls.data / "pairs-train.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
        cls.model = root / "tiny"
        tiny_model(cls.model, [e["prompt"] + T.response(e, "impact") for e in ex])
        cls.root = root
        from benchmarks.joint_dependency import factorial, logic  # the same cases, for the view condition's inputs
        for name, cases in (("v2", logic.generate_split("train", 2)), ("f", [c for i in range(2) for c in factorial.family("train", i)])):
            (root / name).mkdir()
            (root / name / "train.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_condition(self, condition, output, init=None, rank=4, steps=2, extra=()):
        args = ["--condition", condition, "--model", str(self.model), "--data", str(self.data), "--output", str(output),
                "--rank", str(rank), "--accumulate", "2", "--max-steps", str(steps), "--device", "cpu",
                "--no-gradient-checkpointing", "--max-new-tokens", "24", "--group", "2", "--save-every", "1", *extra]
        if init:
            args += ["--init", str(init)]
        T.main(args)
        history = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
        self.assertTrue(history)
        for row in history:
            for k in ("nll", "pair", "preserve", "head", "repair"):
                if k in row:
                    self.assertTrue(math.isfinite(row[k]), (condition, row))
        return history

    def test_all_conditions(self):
        stage1 = self.root / "cad"
        self.run_condition("cad", stage1)
        self.assertTrue((stage1 / "adapter" / "adapter_config.json").exists())
        self.run_condition("sft0", self.root / "sft0", steps=1)
        seen = {}
        for cond in ("cad+", "dpo", "twinpo", "twinipo", "sir", "sir-head", "sir-text", "sir-pres", "sir-rev", "grpo"):
            hist = self.run_condition(cond, self.root / cond, init=stage1, steps=3 if cond != "grpo" else 1)
            seen[cond] = set().union(*hist)
        self.assertIn("pair", seen["dpo"])
        self.assertIn("pair", seen["twinpo"])
        self.assertNotIn("pair", seen["cad+"])
        self.assertTrue({"preserve", "head", "pair"} <= seen["sir"])
        self.assertNotIn("head", seen["sir-head"])
        self.assertNotIn("preserve", seen["sir-pres"])
        self.assertNotIn("pair", seen["sir-rev"])
        self.assertIn("reward", seen["grpo"])
        self.assertTrue((self.root / "sir" / "head.pt").exists())
        self.assertTrue((stage1 / "ref-answer.pt").exists() and (stage1 / "ref-impact.pt").exists())

    def test_cfr_conditions(self):
        from unittest import mock
        from sook.lm import cfr as C
        stage1 = self.root / "cad-cfr"
        self.run_condition("cad", stage1, steps=1)
        with self.assertRaises(SystemExit):  # no own samples yet
            self.run_condition("cfr-sup", self.root / "no-drafts", init=stage1, steps=1)
        rows = []
        for e in (json.loads(line) for line in (self.data / "train.jsonl").read_text().splitlines()):
            neg = e["negatives"][0]["outputs"] if e["negatives"] else {}
            rows.append(C.draft_record(e, [T.response(e, "answer"), T.response(e, "answer", neg), "garbage"]))
        (stage1 / "drafts-train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        seen = {}
        # every corrupted output unflagged, so the confident-error weights are exercised
        with mock.patch.object(C, "P_MISS", 1.0), mock.patch.object(C, "P_COPY", 0.0):
            for cond in ("conf", "repair", "cfr-sup", "cfr-nopen", "cfr-noown"):
                seen[cond] = set().union(*self.run_condition(cond, self.root / cond, init=stage1, steps=2))
        self.assertNotIn("repair", seen["conf"])
        self.assertIn("nll_conf", seen["conf"])  # the answer-only NLL is logged apart from the confidence block
        self.assertNotIn("nll_conf", seen["repair"])
        for cond in ("repair", "cfr-sup", "cfr-nopen", "cfr-noown"):
            self.assertTrue({"repair", "corrupted", "flagged"} <= seen[cond], cond)
        hist = [json.loads(line) for line in (self.root / "cfr-sup" / "training.jsonl").read_text().splitlines()]
        self.assertTrue(any(r.get("unflagged_wrong", 0) > 0 for r in hist))  # weighted confident errors ran
        for cond, init in (("cfr", "cfr-sup"), ("rlcr-only", "conf")):
            hist = self.run_condition(cond, self.root / cond, init=self.root / init, steps=1)
            self.assertIn("reward", set().union(*hist))
            config = json.loads((self.root / cond / "config.json").read_text())
            self.assertEqual(config["objective"]["stage"], 3)
        self.assertEqual(json.loads((self.root / "cfr-sup" / "config.json").read_text())["objective"]["infer"], "selective")

    def test_view_condition(self):
        stage1 = self.root / "cad-view"
        self.run_condition("cad", stage1, steps=1)
        hist = self.run_condition("view", self.root / "view", init=stage1, steps=3,
                                  extra=("--v2", str(self.root / "v2"), "--factorial", str(self.root / "f")))
        seen = set().union(*hist)
        self.assertTrue({"nll", "scope"} <= seen)
        self.assertTrue(all(math.isfinite(r["scope"]) for r in hist if "scope" in r))
        self.assertEqual(json.loads((self.root / "view" / "config.json").read_text())["objective"]["infer"], "view")
        hist = self.run_condition("view-cut-bal", self.root / "view-bal", init=stage1, steps=3,
                                  extra=("--v2", str(self.root / "v2"), "--factorial", str(self.root / "f")))
        self.assertIn("scope", set().union(*hist))
        config = json.loads((self.root / "view-bal" / "config.json").read_text())
        self.assertEqual(config["objective"]["scope_extra"], ["v2", 2])
        self.assertTrue(config["objective"]["keep_cutoff"])
        for cond, keys in (("tcft-mix", {"nll", "critique"}), ("tcft", {"critique"})):
            hist = self.run_condition(cond, self.root / cond, init=stage1, steps=3,
                                      extra=("--v2", str(self.root / "v2"), "--factorial", str(self.root / "f")))
            logged = set().union(*hist)
            self.assertTrue(keys <= logged)
            self.assertEqual("nll" in logged, cond == "tcft-mix")
            self.assertTrue(all(math.isfinite(r["critique"]) for r in hist if "critique" in r))
            self.assertNotIn("infer", json.loads((self.root / cond / "config.json").read_text())["objective"])

    def test_repair_weights_align(self):
        from transformers import AutoTokenizer
        from sook.lm import cfr as C
        from sook.lm import objectives as O
        tok = AutoTokenizer.from_pretrained(self.model)
        enc = T.Encoder(tok)
        e = json.loads((self.data / "train.jsonl").read_text().splitlines()[0])
        heavy = e["fields"][:1]
        text = T.response(e, "answer")
        ids, offsets = enc.response(text)
        tw = C.token_weights(offsets, C.value_spans(text, heavy), 1.0) + [1.0]
        batch = T.collate(tok, [(enc.prompt("short"), enc.response("{}")[0]), (enc.prompt(e["prompt"]), ids)], "cpu")
        labels = batch.labels[:, -batch.keep:]
        weights = torch.ones(labels.shape)
        weights[1, -len(tw):] = torch.tensor(tw)
        marked = [int(t) for t, w in zip(labels[1], weights[1]) if w > 1]
        a, b = C.value_spans(text, heavy)[heavy[0]]
        self.assertIn(text[a:b], tok.decode(marked))  # the weighted tokens cover exactly the value
        self.assertNotIn(-100, marked)
        logits = torch.randn(2, labels.shape[1], len(tok))
        plain = O.nll(logits[1:], labels[1:])
        self.assertAlmostEqual(O.weighted_nll(logits[1:], labels[1:], torch.ones_like(weights[1:])).item(), plain.item(), places=5)
        self.assertGreater(O.weighted_nll(logits[1:], labels[1:], weights[1:]).item(), plain.item())

    def test_goldnll(self):
        from sook.lm import goldnll as G
        stage1 = self.root / "g-cad"
        self.run_condition("cad", stage1, steps=1)
        self.run_condition("cad+", self.root / "g-cadp", init=stage1, steps=1)
        out = G.run(G.parse([str(stage1), str(self.root / "g-cadp"), str(self.root / "g-missing"), "--base",
                             "--model", str(self.model), "--data", str(self.data), "--split", "train", "--limit", "3",
                             "--device", "cpu", "--output", str(self.root / "goldnll.json")]))
        self.assertEqual(set(out["nll"]), {"base", "g-cad", "g-cadp"})
        self.assertEqual(set(out["nll_all_tokens"]), set(out["nll"]))
        self.assertTrue(all(v > 0 and v == v for v in out["nll"].values()))
        self.assertTrue(all(out["nll"][k] != out["nll_all_tokens"][k] for k in out["nll"]))  # values only differ
        self.assertNotEqual(out["nll"]["base"], out["nll"]["g-cad"])  # the adapter was applied, then removed
        again = G.run(G.parse(["--base", "--model", str(self.model), "--data", str(self.data), "--split", "train",
                               "--limit", "3", "--device", "cpu"]))
        self.assertAlmostEqual(again["nll"]["base"], out["nll"]["base"], places=4)
        alone = G.run(G.parse([str(self.root / "g-cadp"), "--model", str(self.model), "--data", str(self.data),
                               "--split", "train", "--limit", "3", "--device", "cpu"]))
        self.assertAlmostEqual(alone["nll"]["g-cadp"], out["nll"]["g-cadp"], places=4)  # no adapter stacking

    def test_resume(self):
        out = self.root / "resume"
        self.run_condition("cad", out, steps=1)
        hist = self.run_condition("cad", out, steps=2)
        self.assertEqual([r["step"] for r in hist], [1, 2])


if __name__ == "__main__":
    unittest.main()
