"""Exercise the training and reload CLI without downloading pretrained weights."""
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from string import ascii_uppercase
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.schema import write_episodes
from benchmarks.timelinegen.generator import make_world
from sook.paired_sft import main


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("torch", "transformers", "peft")),
                     "install the sft extra for the checkpoint test")
class CheckpointTests(unittest.TestCase):
    def test_paired_step_updates_adapter_and_reloads_identical_predictions(self):
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"WANDB_MODE": "disabled",
                                                                   "TQDM_DISABLE": "1"}):
            root = Path(tmp)
            model_dir = root / "tiny"
            tokens = ["<pad>", "<unk>", "<eos>", *ascii_uppercase]
            vocab = {token: i for i, token in enumerate(tokens)}
            raw = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
            raw.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>",
                                                unk_token="<unk>", eos_token="<eos>")
            tokenizer.chat_template = "{{ messages[0]['content'] }}\n"
            tokenizer.save_pretrained(model_dir)
            config = Qwen3Config(vocab_size=len(vocab), hidden_size=16, head_dim=8,
                                 intermediate_size=24, num_hidden_layers=1, num_attention_heads=2,
                                 num_key_value_heads=1, pad_token_id=0, eos_token_id=2, bos_token_id=2)
            Qwen3ForCausalLM(config).save_pretrained(model_dir)
            train_file, dev_file = root / "train.jsonl", root / "dev.jsonl"
            write_episodes(train_file, [make_world(1, "train", 911, True)])
            write_episodes(dev_file, [make_world(2, "dev", 911, False)])
            output, reload = root / "out", root / "reload"
            common = ["--data", str(dev_file), "--device", "cpu"]
            with patch("sys.argv", ["sook-paired", "train", *common, "--model", str(model_dir),
                                    "--train", str(train_file), "--max-steps", "1", "--output", str(output)]):
                main()
            weights = load_file(output / "adapter" / "adapter_model.safetensors")
            self.assertTrue(any(torch.count_nonzero(w) for k, w in weights.items() if "lora_B" in k))
            step = json.loads((output / "training.jsonl").read_text())
            self.assertEqual(step["examples_seen"], 2)
            self.assertEqual(step["target_tokens"], 2)
            self.assertGreater(step["prompt_tokens"], 2)
            with patch("sys.argv", ["sook-paired", "evaluate", *common, "--adapter", str(output / "adapter"),
                                    "--output", str(reload)]):
                main()
            for name in ("metrics.json", "predictions.jsonl"):
                self.assertEqual((output / "adapted" / name).read_bytes(), (reload / "adapted" / name).read_bytes())
            data = [json.loads(line) for line in (reload / "adapted/predictions.jsonl").read_text().splitlines()]
            scores = json.loads((reload / "adapted/metrics.json").read_text())["methods"]["paired_sft"]
            self.assertEqual(scores["total_input_tokens"], sum(r["input_tokens"] for r in data))
            self.assertEqual(scores["evidence_accuracy"]["n"], 9)
            # Held-out timelines from another source load the same adapter; training data does not.
            stress_file = root / "stress.jsonl"
            write_episodes(stress_file, [replace(make_world(3, "test", 911, True), source="stress")])
            with patch("sys.argv", ["sook-paired", "evaluate", "--data", str(stress_file), "--device", "cpu",
                                    "--adapter", str(output / "adapter"), "--output", str(root / "stress")]):
                main()
            stress = json.loads((root / "stress/adapted/metrics.json").read_text())
            self.assertEqual((stress["source"], stress["methods"]["paired_sft"]["evidence_accuracy"]["n"]),
                             ("stress", 9))
            with patch("sys.argv", ["sook-paired", "evaluate", "--data", str(train_file), "--device", "cpu",
                                    "--adapter", str(output / "adapter"), "--output", str(root / "leak")]), \
                    self.assertRaisesRegex(ValueError, "held-out split"):
                main()
            # Notice text: train on seen wording, score unseen wording; forms cannot be mixed.
            from benchmarks.timelinegen.narrate import narrate
            from benchmarks.timelinegen.stories import make_story
            nl_train, nl_test = root / "nl-train.jsonl", root / "nl-test.jsonl"
            write_episodes(nl_train, [narrate(make_story("family-0001", "retro", 911, True, "train"), "seen", 911)])
            write_episodes(nl_test, [narrate(make_story("family-0002", "postpone", 911, True, "test"), "unseen", 911)])
            with patch("sys.argv", ["sook-paired", "train", "--data", str(nl_test), "--device", "cpu",
                                    "--model", str(model_dir), "--train", str(nl_train), "--max-steps", "1",
                                    "--output", str(root / "nl")]):
                main()
            nl = json.loads((root / "nl/adapted/metrics.json").read_text())
            self.assertEqual(nl["source"], "timelinegen-nl")
            with patch("sys.argv", ["sook-paired", "train", "--data", str(nl_test), "--device", "cpu",
                                    "--model", str(model_dir), "--train", str(train_file), "--max-steps", "1",
                                    "--output", str(root / "mixed")]), \
                    self.assertRaisesRegex(ValueError, "same input form"):
                main()


class TrainingGroupTests(unittest.TestCase):
    def test_all_probes_add_abstention_and_conditional_targets(self):
        from benchmarks.timelinegen.stories import make_story
        from sook.paired_sft import ABSTAIN, training_pairs

        fixed = make_world(3, "train", 911, True)
        self.assertEqual([len(g) for g in training_pairs([fixed], "e2e4")], [2, 2])
        groups = training_pairs([fixed])
        # E4 pair, E2 half of the triplet, then the two conditional probes, abstention and return.
        self.assertEqual([len(g) for g in groups], [2, 2, 1, 1, 1, 1])
        self.assertEqual(sum(label == ABSTAIN for g in groups for _, label in g), 1)
        self.assertEqual(sum("shift." in prompt.splitlines()[-1] for g in groups for prompt, _ in g), 2)

        story = make_story("family-0003", "retro", 911, True, "train")
        groups = training_pairs([story])
        # Valid-time pairs (condition, start) stay together; the repeated current query is dropped.
        self.assertEqual(sorted(len(g) for g in groups), [1, 2, 2, 2, 2])
        self.assertEqual(sum(len(g) for g in groups), len(story.probes) - 1)
        start = next(g for g in groups if any(label == ABSTAIN for _, label in g))
        self.assertEqual(len(start), 2)
        with self.assertRaises(ValueError):
            training_pairs([story], "e2")

    def test_notice_prompts_hide_structured_fields(self):
        from benchmarks.timelinegen.narrate import narrate
        from benchmarks.timelinegen.stories import make_story
        from sook.paired_sft import training_pairs

        story = narrate(make_story("family-0003", "chain", 911, True, "train"), "seen", 911)
        prompt = training_pairs([story])[0][0][0]
        self.assertIn("ID | posted | notice", prompt)
        self.assertNotIn("valid from", prompt)
        visible = [r for r in story.records if r.recorded_at <= story.probes[0].query.known_at]
        self.assertTrue(all(f"| {r.recorded_at} | {r.text}" in prompt for r in visible))
