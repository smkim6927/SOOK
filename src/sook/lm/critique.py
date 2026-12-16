"""Critique fine-tuning baseline in the style of TCFT (Ding et al., NeurIPS 2026) on SOOK-JTD (docs/44 3.8).

TCFT trains a model to judge whether a candidate response is admissible under a cutoff and to name what in it
leaks, instead of imitating answers. As in critique fine-tuning, the tuned model then answers directly (our
reading: the paper's inference section is to be re-checked before a table calls this row TCFT). Here the
candidate is the gold answer or the answer the resolver gives when the query's cutoff is ignored, and the
critique is exact, with no teacher model: the candidate's outputs that hold only with records logged or issued
after the cutoff, and a verdict.

  critique prompt  rules 1-7 + the critique rule + the case text + the candidate answer
  critique target  {"violations": ["R2", "D1"], "verdict": "inadmissible"}
"""
import json

from benchmarks.joint_dependency.render import INSTRUCTIONS_NEUTRAL, render
from benchmarks.joint_dependency.resolver import key, outputs, resolve

CRITIQUE_RULE = ('8. Critique: do not answer the query. Below the case is a candidate answer. List the ids of its '
                 'outputs (rules and outcomes) whose value can only be obtained by using records the query may not '
                 'use because of its cutoff, and give a verdict. If the query gives no cutoff, the list is empty.\n'
                 'Answer with one JSON object: {"violations": ["R2", "D1"], "verdict": "inadmissible"} or '
                 '{"violations": [], "verdict": "admissible"}.')


def critique_instruction(lang="en"):
    return INSTRUCTIONS_NEUTRAL[lang].split("\n8. ")[0] + "\n" + CRITIQUE_RULE


def leaked(data):
    """{output id: value} of the outputs that change when the query's cutoff is ignored (every record used);
    empty without a cutoff or when the late records change nothing."""
    cut = data["question"]["known_at"]
    if cut is None:
        return {}
    known, everything = outputs(resolve(data, cut)), outputs(resolve(data, None))
    return {f: everything[f] for f in sorted(known, key=key) if everything[f] != known[f]}


def critique_prompt(data, candidate, lang="en"):
    from sook.lm import real as R
    if R.is_real(data):
        rule = CRITIQUE_RULE.split(": ", 1)[1].replace('["R2", "D1"]', '["A"]')
        return R.HEAD[R.kind(data)] + "\nCritique: " + rule + "\n\n" + data["text"] + "\n\n## Candidate answer\n" + candidate
    return critique_instruction(lang) + "\n\n" + render(data, lang, "neutral") + "\n\n## Candidate answer\n" + candidate


def critique_target(violations):
    return json.dumps({"violations": list(violations), "verdict": "inadmissible" if violations else "admissible"},
                      ensure_ascii=False, separators=(", ", ": "))
