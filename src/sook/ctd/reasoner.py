"""Decoding model outputs into answers, and the hybrid symbolic step.

`decode` turns a batch's outputs into per-case predictions deterministically (argmax; ties go to
the earlier candidate): the neural versions, the neural decision labels (D1 / D2 heads), the
evidence (records of each rule's chosen candidate set the evidence head marks), the per-rule
logits and the case summary (for calibration).

`hybrid` is the symbolic step and is reported as such: given the predicted versions, the final
decisions (labels and amounts) are executed by the resolver's decision function on the
observable record (the structured view, or the LLM transcription on the NL track), and the
anchor dates are read from that record as known at the cutoff. A method whose final decisions
come from `hybrid` is a hybrid neural-symbolic method, not a neural-only one.
"""
import torch

from benchmarks.joint_dependency.resolver import decision_for, iso, snapshot
from sook.ctd.data import D1_LABELS, D2_LABELS, INSUFFICIENT


def decode(batch, out, evidence_threshold=0.5):
    logits = out["logits"].detach().float().cpu()
    evidence = torch.sigmoid(out["evidence"].detach().float()).cpu()
    decision = out["decision"].detach().float().cpu()
    case_vec = out["case"].detach().float().cpu()
    cands = batch.group_cands.cpu()
    preds = [{"versions": {}, "probs": {}, "logits": [], "evidence": set(), "case_id": cid} for cid in batch.cases]
    for g_i, (e_i, rid) in enumerate(batch.groups):
        valid = cands[g_i] >= 0
        lg = logits[g_i][valid]
        pick = int(torch.argmax(lg))  # first maximum: deterministic
        row = int(cands[g_i][pick])
        preds[e_i]["versions"][rid] = batch.versions[row]
        preds[e_i]["probs"][rid] = torch.softmax(lg, 0).tolist()
        preds[e_i]["logits"].append(lg)
        for j, key in enumerate(batch.keys[row]):
            if key != INSUFFICIENT and evidence[row, j] > evidence_threshold:
                preds[e_i]["evidence"].add(key)
    n1 = len(D1_LABELS)
    for e_i, p in enumerate(preds):
        p["neural_decisions"] = {"D1": D1_LABELS[int(decision[e_i, :n1].argmax())],
                                 "D2": D2_LABELS[int(decision[e_i, n1:].argmax())]}
        p["case_vector"] = case_vec[e_i]
        p["logits"] = (torch.nn.utils.rnn.pad_sequence(p["logits"], batch_first=True, padding_value=float("-inf"))
                       if p["logits"] else torch.zeros(0, 1))
        p["evidence"] = sorted(p["evidence"])
    return preds


def hybrid(data, versions):
    """Decisions executed from predicted versions, and as-known anchor dates, on an observable record."""
    known_at = data["question"]["known_at"]
    dates, _, _ = snapshot(data, known_at)
    anchors = {r["id"]: iso(dates.get(r["anchor"])) or INSUFFICIENT for r in data["rules"]}
    full = {r["id"]: versions.get(r["id"], INSUFFICIENT) for r in data["rules"]}
    try:
        decisions = decision_for(data, known_at, full) or {}
    except (KeyError, ValueError, TypeError):
        decisions = {}
    return anchors, decisions
