"""Regression checks for time leakage, family isolation, evidence scoring and adapters."""
import contextlib
from dataclasses import replace
from datetime import date, timedelta
import hashlib
from http.client import IncompleteRead
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from baselines.nl import blind
from baselines.selectors import resolve, temporal_resolver
from benchmarks.adapters.atoke import questions as atoke_questions
from benchmarks.adapters.memconflict import questions as memconflict_questions
from benchmarks.adapters.timeconflict import UnscorableRange, adapt, anchors, interval, named_span
from benchmarks.adapters.timeconflict import prepare as prepare_timeconflict
from benchmarks.schema import EVENT, Episode, MemoryRecord, Query
from benchmarks.timelinegen.generator import generate, make_world
from benchmarks.timelinegen.narrate import narrate, parse, read_day
from benchmarks.timelinegen.stories import STORIES, make_story
from benchmarks.timelinegen.validator import validate_episode, validate_split
from evaluation.factors import deciding_factor
from evaluation.fields import field_scores
from evaluation.metrics import summarize
from evaluation.runner import run_episode
from sook.memory import MemoryBank
from sook.models import TemporalGate
from sook.training import train


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.early = make_world(1, "test", 911, True)
        self.late = make_world(1, "test", 911, False)

    def test_as_known_change_and_control(self):
        for world, changes in [(self.early, True), (self.late, False)]:
            rows = list(run_episode(world, "temporal_resolver"))
            self.assertNotEqual(rows[0]["known_at"], rows[1]["known_at"])
            self.assertEqual(rows[0]["valid_at"], rows[1]["valid_at"])
            self.assertEqual(rows[0]["selected"] != rows[1]["selected"], changes)
            self.assertTrue(all(r["evidence_correct"] for r in rows))

    def test_private_future_notice_is_unavailable(self):
        q = self.early.probes[0].query
        bank = MemoryBank()
        for record in reversed(self.early.records):
            bank.observe(record)
        visible = bank.snapshot(q.known_at)
        self.assertFalse(any(r.supersedes is not None for r in visible))
        self.assertEqual(temporal_resolver(visible, q), self.early.probes[0].gold_id)

    def test_stale_evidence_can_have_correct_answer(self):
        scores = summarize(list(run_episode(self.early, "versioned_rag")))
        self.assertEqual(scores["answer_accuracy"]["hits"], 9)
        self.assertLess(scores["evidence_accuracy"]["hits"], 9)
        self.assertGreater(scores["suppression_leakage"]["hits"], 0)

    def test_switch_group_uses_one_bank_and_penalizes_deletion(self):
        persistent = summarize(list(run_episode(self.early, "temporal_resolver")))
        destructive = summarize(list(run_episode(self.early, "hard_forgetting")))
        self.assertEqual(persistent["stateful_switching_accuracy"]["hits"], 1)
        self.assertEqual(destructive["reactivation_accuracy"]["hits"], 0)
        self.assertLess(destructive["mean_stored_records"], persistent["mean_stored_records"])
        # Same rule as the resolver: its errors come from deleted records, never from stale picks,
        # so it cannot coincide with append-only.
        self.assertEqual(destructive["suppression_leakage"]["hits"], 0)
        appended = [r["selected"] for r in run_episode(self.early, "append_only")]
        self.assertNotEqual(appended, [r["selected"] for r in run_episode(self.early, "hard_forgetting")])

    def test_half_open_condition_and_abstention(self):
        rows = list(run_episode(self.early, "temporal_resolver"))
        scoped = self.early.probes[5]
        boundary = self.early.probes[6]
        self.assertNotEqual(rows[5]["selected"], rows[6]["selected"])
        scoped_record = next(r for r in self.early.records if r.memory_id == scoped.gold_id)
        self.assertEqual(scoped_record.valid_until, boundary.query.valid_at)
        self.assertIsNone(rows[7]["selected"])

    def test_gold_never_reaches_nonoracle(self):
        altered = replace(self.early, probes=tuple(replace(p, gold_id=None) for p in self.early.probes))
        before = [r["selected"] for r in run_episode(self.early, "temporal_resolver")]
        after = [r["selected"] for r in run_episode(altered, "temporal_resolver")]
        self.assertEqual(before, after)

    def test_split_is_deterministic_and_rejects_family_leakage(self):
        episodes = list(generate(10, 911))
        validate_split(episodes)
        self.assertEqual(episodes, list(generate(10, 911)))
        self.assertEqual(Episode.from_json(episodes[0].to_json()), episodes[0])
        with self.assertRaisesRegex(ValueError, "family split leakage"):
            validate_split([self.early, replace(self.late, split="train")])

    def test_varied_stories_hold_out_story_types_and_vary_offsets(self):
        from collections import Counter

        args = (30, 911, ["retro", "chain", "distractors"], ["postpone", "unlinked"], 10)
        episodes = list(generate(*args))
        validate_split(episodes)
        self.assertEqual(episodes, list(generate(*args)))
        self.assertEqual(Counter(e.split for e in episodes),
                         {"train": 36, "dev": 12, "test": 12, "heldout": 20})
        # Gaps differ between families: the as-known question no longer sits on one offset.
        offsets = {(e.probes[0].query.valid_at - e.records[0].valid_from).days
                   for e in episodes if e.split == "test"}
        self.assertGreater(len(offsets), 3)
        # Postponed corrections and unlinked restatements occur only in the held-out split.
        def kinds(e):
            pairs = {p.bitemporal_pair for p in e.probes}
            linked = any(r.supersedes for r in e.records)
            return "postpone" if "postponed" in pairs else "unlinked" if not linked else "other"
        self.assertEqual({kinds(e) for e in episodes if e.split != "heldout"}, {"other"})
        self.assertEqual({kinds(e) for e in episodes if e.split == "heldout"}, {"postpone", "unlinked"})
        for method in ("temporal_resolver", "oracle"):
            rows = [row for e in episodes for row in run_episode(e, method)]
            self.assertTrue(all(row["evidence_correct"] for row in rows), method)
        with self.assertRaisesRegex(ValueError, "must not occur"):
            list(generate(30, 911, ["retro"], ["retro"], 2))

    def test_bitemporal_pair_requires_same_valid_time(self):
        p = self.early.probes[1]
        changed = replace(p, query=replace(p.query, valid_at=self.early.probes[2].query.valid_at))
        altered = replace(self.early, probes=(self.early.probes[0], changed, *self.early.probes[2:]))
        with self.assertRaisesRegex(ValueError, "fixed valid time"):
            validate_episode(altered)

    def test_fit_rejects_external_and_test_data_and_roundtrips(self):
        for ep in [self.early, replace(self.early, split="train", source="external")]:
            with self.assertRaisesRegex(ValueError, "only the TimelineGen training"):
                train([ep])
        model = train([replace(self.early, split="train")], epochs=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gate.json"
            model.save(path)
            self.assertEqual(model, TemporalGate.load(path))
        self.assertTrue(any(w != 0. for w in model.weights))

    def test_gate_ties_follow_record_time_not_identifiers(self):
        # Two unlinked announcements for the same effective day have identical gate features.
        gate = train([e for e in generate(30, 911) if e.split == "train"])
        start = date(2021, 1, 1)

        def record(memory_id, value, valid, written):
            return MemoryRecord(memory_id, "S", "desk", value, f"The desk for S is {value}.",
                                start + timedelta(valid), None, start + timedelta(written), None, memory_id)
        query = Query("q", "What was the desk for S?", "S", "desk", start + timedelta(11), start + timedelta(9))
        for first, second in (("m1", "m2"), ("m2", "m1")):
            records = [record("m0", "Old", 0, 0), record(first, "A", 10, 5), record(second, "B", 10, 8)]
            self.assertEqual(gate.select(records, query), second)
        same_day = [record("m0", "Old", 0, 0), record("m1", "A", 10, 5), record("m2", "B", 10, 5)]
        self.assertIsNone(gate.select(same_day, query))

    def test_deciding_factor_marks_where_recency_is_not_enough(self):
        start = date(2021, 1, 1)
        old = MemoryRecord("m0", "S", "desk", "Old", "", start, None, start, None, "m0")
        notice = MemoryRecord("m1", "S", "desk", "New", "", start + timedelta(12), None,
                              start + timedelta(8), None, "m1")
        # A correction recorded on day 10 postpones the change to day 15.
        later = replace(notice, memory_id="m2", valid_from=start + timedelta(15),
                        recorded_at=start + timedelta(10), supersedes="m1", source_id="m2")

        def ask(valid, known):
            return Query("q", "", "S", "desk", start + timedelta(valid), start + timedelta(known))
        # Before the correction arrives, the latest valid record is simply right.
        self.assertEqual(deciding_factor([old, notice], ask(13, 9), "m1"), "valid_time")
        # After it, the newest valid record (the notice) is revoked: only the link gives "Old".
        self.assertEqual(deciding_factor([old, notice, later], ask(13, 11), "m0"), "link")
        self.assertEqual(deciding_factor([old, notice, later], ask(13, 11), "m1"), "unresolved")
        self.assertEqual(deciding_factor([old], ask(-5, 9), None), "abstain")


class AdapterTests(unittest.TestCase):
    def test_dates_points_and_abutting_intervals(self):
        one = interval("2020-01-01")
        self.assertEqual(one[1], date(2020, 1, 2))
        old = interval("2020-01-01 to 2020-02-01")
        new = interval("2020-02-01 to ...")
        a, b = anchors(old, new)
        self.assertLess(a, new[0])
        self.assertGreaterEqual(b, old[1])
        with self.assertRaisesRegex(UnscorableRange, "inverted"):
            interval("2024-03-04 to 2023-03-04")
        with self.assertRaisesRegex(UnscorableRange, "no_exclusive_updated_anchor"):
            anchors(old, interval("2020-02-01"))

    @staticmethod
    def timeconflict_row(before_question="Where in 2001?"):
        return {"case_id": 2, "requested_rewrite": {"subject": "S"}, "answer": "A", "new_answer": "B",
                "_raw": {"relation_label": "place", "before_time_range": "2001-01-01",
                         "after_time_range": "2002-01-01 to ..."},
                "qa_evaluation": {"before": {"question": [before_question], "answer": "A"},
                                  "after": {"question": ["Where since 2002?"], "answer": "B"}}}

    def test_external_missing_publication_is_valid_time_only(self):
        episode = adapt(self.timeconflict_row(), "factual")
        validate_episode(episode)
        scores = summarize(list(run_episode(episode, "temporal_resolver")))
        self.assertEqual(scores["temporal_conflict_paired_accuracy"]["hits"], 1)
        self.assertIsNone(scores["bitemporal_paired_accuracy"]["rate"])

    def test_inventory_counts_anchors_away_from_the_asked_date(self):
        self.assertEqual(named_span("In December 2023, who?"), (date(2023, 12, 1), date(2024, 1, 1)))
        self.assertEqual(named_span("In 1980, who?"), (date(1980, 1, 1), date(1981, 1, 1)))
        for other in ("In early 2020, who?", "In Spring 2020, who?", "Between 2018 and 2020, who?"):
            self.assertIsNone(named_span(other))
        # A one-day fact asked about two years later: the anchor stays on the fact's own day.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "TimeConflict_Factual_1k.jsonl"
            source.write_text(json.dumps(self.timeconflict_row("In 2003, where?")) + "\n", encoding="utf-8")
            stats = prepare_timeconflict(source, Path(tmp))
        self.assertEqual([stats[k] for k in ("before_names_a_date", "before_anchor_outside_named_date",
                                             "before_gold_misses_named_date")], [1, 1, 1])

    def test_native_session_cutoff(self):
        row = {"ID": "p", "Full_Session_Chain": [
            {"Session_ID": i, "Session_Questions": [
                {"question_id": "q", "conflict_type": "dynamic", "question": "Which?",
                 "answer": f"value {i}"}]} for i in (1, 2)]}
        qs = list(memconflict_questions(row))
        self.assertEqual([q.context_count for q in qs], [1, 2])

    def test_atoke_pairs_each_edit_with_its_own_history(self):
        def edit(true, new, period):
            return {"target_true": {"str": true}, "target_new": {"str": new},
                    "evaluation": {"time_questions": f"Which club does P play for {period}?"}}
        row = {"case_id": 7,
               "requested_rewrite": [edit("A", "B", "from 2001 to 2002"), edit("B", "C", "from 2003 to 2004")],
               "history_evaluation": [{"time_questions": "Which club did P play for from 2000 to 2001?"},
                                      {"time_questions": "Which club did P play for from 2001 to 2002?"}]}
        self.assertEqual([(q.key, q.question, q.answer) for q in atoke_questions(row)], [
            ("7/0/updated", "Which club does P play for from 2001 to 2002?", "B"),
            ("7/0/historical", "Which club did P play for from 2000 to 2001?", "A"),
            ("7/1/updated", "Which club does P play for from 2003 to 2004?", "C"),
            ("7/1/historical", "Which club did P play for from 2001 to 2002?", "B")])
        extension = {"case_id": 8, "requested_rewrite": edit("A", "A", "from 2000 to 2005")}
        self.assertEqual([q.kind for q in atoke_questions(extension)], ["updated"])
        row["history_evaluation"].pop()
        with self.assertRaisesRegex(ValueError, "unaligned"):
            list(atoke_questions(row))

    @unittest.skipUnless(importlib.util.find_spec("rank_bm25"), "needs the data extra (rank-bm25)")
    def test_longmemeval_gold_is_user_evidence_and_recall_counts_it(self):
        from evaluation.longmemeval_retrieval import run

        def turn(role, text, evidence=False):
            return {"role": role, "content": text, "has_answer": evidence}
        rows = [
            {"question_id": "q1", "question_type": "t", "question": "where did I park the red car",
             "haystack_sessions": [[turn("user", "I baked bread today")],
                                   [turn("user", "I parked the red car on level three", True)],
                                   [turn("user", "the car keys are in the drawer", True)],
                                   [turn("user", "nice weather"), turn("assistant", "red car", True)]]},
            {"question_id": "q2_abs", "question_type": "t", "question": "anything",
             "haystack_sessions": [[turn("user", "x", True)]]},
            {"question_id": "q3", "question_type": "t", "question": "what color",
             "haystack_sessions": [[turn("user", "hello"), turn("assistant", "blue", True)]]},
        ]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            run(rows, Path(tmp))
            summary = json.loads((Path(tmp) / "metrics.json").read_text())
        self.assertEqual((summary["abstention"], summary["without_user_turn_evidence"], summary["evaluated"]),
                         (1, 1, 1))
        recall = {key: value["hits"] for key, value in summary["metrics"].items()}
        # Gold is sessions 1 and 2; session 3's evidence sits in an assistant turn, as upstream scores it.
        self.assertEqual((recall["recall_any@1"], recall["recall_all@1"], recall["recall_all@5"]), (1, 0, 1))


class NoticeTests(unittest.TestCase):
    """Notices must state every field (exact read-back) while limited readers miss what they lack."""

    def test_every_wording_reads_back_and_books_do_not_overlap(self):
        notices = 0
        for family in range(20):
            for story in STORIES:
                for crosses in (True, False):
                    episode = make_story(f"family-{family:04d}", story, 7, crosses, "test")
                    for book in ("seen", "unseen"):
                        for discourse in (False, True):
                            # narrate raises unless parse + compose recover every field and link.
                            for r in narrate(episode, book, 7, discourse).records:
                                notices += 1
                                self.assertEqual(parse(r.text, r.recorded_at, ("seen",)) is not None,
                                                 book == "seen", r.text)
        self.assertGreater(notices, 6000)
        self.assertEqual(read_day("February 29", date(2023, 3, 1), ("unseen",)), date(2024, 2, 29))

    def test_readers_never_see_fields_and_each_misses_what_it_lacks(self):
        episode = make_story("family-0007", "postpone", 7, True, "test")
        hits = lambda nl, method: sum(r["evidence_correct"] for r in run_episode(nl, method))  # noqa: E731
        n = len(episode.probes)
        for book in ("seen", "unseen"):
            plain, discourse = narrate(episode, book, 7), narrate(episode, book, 7, True)
            self.assertEqual((hits(plain, "nl_rule_full"), hits(discourse, "nl_rule_full")), (n, n))
            # A date tagger anchored to the posting day reads plain notices but not shifted ones.
            self.assertEqual(hits(plain, "nl_generic"), n)
            self.assertLess(hits(discourse, "nl_generic"), n)
            self.assertEqual(hits(plain, "nl_rule_seen") == n, book == "seen")
        with self.assertRaises(ValueError):
            list(run_episode(narrate(episode, "seen", 7), "versioned_rag"))
        self.assertTrue(all(v is None for k, v in vars(blind(episode.records[0])).items()
                            if k not in ("memory_id", "text", "recorded_at", "source_id")))

    def test_llm_reader_resolves_what_it_writes(self):
        from baselines.llm_reader import LLMReader, answer
        for story in ("chain", "linked"):
            episode = narrate(make_story("family-0007", story, 7, True, "test"), "unseen", 7, True)
            gold = {r.text: r for r in episode.records}
            events = {r.subject: r for r in episode.records if r.relation == EVENT}

            def oracle(prompts):  # writes the hidden fields of the notice each prompt asks about
                lines = [p.split("\nNotice [", 1)[1].split("\nJSON:")[0] for p in prompts]
                return ["```json\n" + answer(gold[line.split(": ", 1)[1]], episode.records, events) + "\n```"
                        for line in lines]
            reader = LLMReader(oracle)
            rows = list(run_episode(episode, "llm_reader", reader))
            self.assertTrue(all(r["evidence_correct"] for r in rows), story)
            self.assertEqual(field_scores([episode], lambda records, query: reader.rebuild(records))["exact"], 1.0)
        rows = list(run_episode(episode, "llm_reader", LLMReader(lambda prompts: ["no idea"] * len(prompts))))
        self.assertTrue(all(r["selected"] is None for r in rows))


class StatusAnchorTests(unittest.TestCase):
    """Ported public-notice phenomena: drafts stay stored but out of force; event-dated starts wait."""

    def test_rule_reads_status_and_anchor_and_readers_differ(self):
        late = make_story("family-0003", "followup", 7, False, "test")
        early = make_story("family-0003", "linked", 7, True, "test")
        for episode, factor in ((late, "status"), (early, "anchor")):
            rows = list(run_episode(episode, "temporal_resolver"))
            self.assertTrue(all(r["evidence_correct"] for r in rows))
            self.assertIn(factor, {r["factor"] for r in rows})
        draft = next(r for r in late.records if r.status == "draft")
        asked = replace(late.probes[0].query, valid_at=draft.valid_from, known_at=draft.recorded_at)
        self.assertNotEqual(resolve(late.records, asked, corrections=True), draft.memory_id)
        self.assertEqual(resolve(late.records, asked, corrections=True, status=False), draft.memory_id)
        nl = narrate(early, "seen", 7)
        hits = lambda method: sum(r["evidence_correct"] for r in run_episode(nl, method))  # noqa: E731
        self.assertEqual(hits("nl_rule_full"), len(nl.probes))
        self.assertLess(hits("nl_generic"), len(nl.probes))  # dates the order by its posting day
        self.assertEqual(sum(r["evidence_correct"] for r in run_episode(narrate(late, "unseen", 7), "nl_generic")),
                         len(late.probes))  # a leading "unsigned" clause is a generic cue

    def test_matched_worlds_share_everything_but_the_contrast(self):
        a, b = (make_story("family-0003", "followup", 7, crosses, "test") for crosses in (True, False))
        key = lambda r: (r.subject, r.value, r.valid_from, r.recorded_at)  # noqa: E731
        self.assertEqual(sorted(map(key, a.records)), sorted(map(key, b.records)))
        self.assertEqual({r.status for r in a.records} ^ {r.status for r in b.records}, {"draft"})


class CompareTests(unittest.TestCase):
    def test_family_sign_flip_and_matching(self):
        from evaluation.compare import compare, sign_flip_p
        self.assertAlmostEqual(sign_flip_p([0.1] * 6), 2 / 64)
        self.assertEqual(sign_flip_p([0.1, -0.1]), 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            rows = [{"method": m, "family": f"f{i}", "query": f"q{q}", "factor": "link" if q else "valid_time",
                     "evidence_correct": m == "a" or q == 0} for m in ("a", "b") for i in range(6) for q in (0, 1)]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            result = compare((path, "a"), (path, "b"))
            self.assertEqual((result["delta"], result["a_better"], result["sign_flip_p"]), (0.5, 6, 2 / 64))
            self.assertEqual(compare((path, "a"), (path, "b"), "valid_time")["delta"], 0)
            # As whole units: a's pair (q0, q1) is right in every family, b's never is.
            paired = [dict(r, episode=r["family"], pair="p") for r in rows]
            path.write_text("".join(json.dumps(r) + "\n" for r in paired))
            self.assertEqual(compare((path, "a"), (path, "b"), unit="pair")["delta"], 1.0)
            # Across matched worlds: q1 of both worlds (two episodes of one family) forms one unit.
            worlds = [dict(r, episode=f"{r['family']}-{w}", contrast=r["query"]) for r in rows for w in (0, 1)]
            path.write_text("".join(json.dumps(r) + "\n" for r in worlds))
            self.assertEqual(compare((path, "a"), (path, "b"), unit="contrast")["delta"], 0.5)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows if not (r["method"] == "b" and r["family"] == "f0")))
            with self.assertRaises(ValueError):
                compare((path, "a"), (path, "b"))


class DataSetupTests(unittest.TestCase):
    def test_download_retries_a_transfer_cut_off_mid_body(self):
        spec = importlib.util.spec_from_file_location(
            "fetch_external", Path(__file__).resolve().parents[1] / "scripts/fetch_external.py")
        fetch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fetch)
        body = b"verified bytes"
        item = {"source": "f.bin", "name": "f.bin", "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest()}

        class CutOff(io.BytesIO):
            def read(self, *args):
                raise IncompleteRead(b"")
        replies = [CutOff(), io.BytesIO(body)]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(fetch, "RAW", Path(tmp)), \
                mock.patch.object(fetch, "urlopen", lambda request, timeout: replies.pop(0)), \
                mock.patch.object(fetch.time, "sleep"):
            fetch.materialize("toy", {"hf": "org/toy", "revision": "r"}, item)
            self.assertEqual((Path(tmp) / "toy/f.bin").read_bytes(), body)


if __name__ == "__main__":
    unittest.main()


class CompareIntegrityTests(unittest.TestCase):
    def write(self, path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_same_counts_different_questions_are_refused_and_estimands_differ(self):
        import tempfile
        from evaluation.compare import compare, holm
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"
            # case A: 1 question right for a; case B: 10 questions, all wrong for both
            rows_a = [{"method": "x", "family": "A", "query": "q0", "ok": True}] + \
                     [{"method": "x", "family": "B", "query": f"q{i}", "ok": False} for i in range(10)]
            rows_b = [dict(r, method="y", ok=False) for r in rows_a]
            self.write(a, rows_a)
            self.write(b, rows_b)
            r = compare((a, "x"), (b, "y"), field="ok")
            self.assertAlmostEqual(r["delta"], .5)            # case-macro
            self.assertAlmostEqual(r["delta_micro"], 1 / 11)  # question-micro
            self.write(b, [dict(r, query=r["query"] + "'") for r in rows_b])  # same counts, other ids
            with self.assertRaises(ValueError):
                compare((a, "x"), (b, "y"), field="ok")
            self.write(b, [dict(r, gold=["other"]) for r in rows_b])
            self.write(a, [dict(r, gold=["ref"]) for r in rows_a])
            with self.assertRaises(ValueError):               # same ids, different reference answers
                compare((a, "x"), (b, "y"), field="ok")
        self.assertEqual(holm({"p1": .01, "p2": .04, "p3": .03}), {"p1": .03, "p3": .06, "p2": .06})
