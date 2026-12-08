"""Calibration of a per-case confidence against a binary correctness label (standard library only).

For SOOK-JTD the label is joint exact match: every rule version and every decision correct.

  brier  mean squared error between confidence and correctness
  ece    expected calibration error over `bins` equal-width bins of [0, 1] (default 10; the last
         bin includes 1.0): sum over bins of (bin share) x |accuracy - mean confidence|
  aurc   area under the risk-coverage curve: cases ordered by falling confidence, risk = error
         rate among the covered cases, averaged over the N coverage points. Ties in confidence are
         covered together: every case of a tied group gets the risk at the end of the group, so
         the value does not depend on the input order.
"""


def _check(confidence, correct):
    confidence, correct = [float(c) for c in confidence], [bool(y) for y in correct]
    if len(confidence) != len(correct) or not confidence:
        raise ValueError("need equally many confidences and labels, at least one")
    if any(not 0.0 <= c <= 1.0 for c in confidence):
        raise ValueError("confidences must lie in [0, 1]")
    return confidence, correct


def brier(confidence, correct):
    confidence, correct = _check(confidence, correct)
    return sum((c - y) ** 2 for c, y in zip(confidence, correct)) / len(correct)


def ece(confidence, correct, bins=10):
    confidence, correct = _check(confidence, correct)
    groups = [[] for _ in range(bins)]
    for c, y in zip(confidence, correct):
        groups[min(int(c * bins), bins - 1)].append((c, y))
    return sum(len(g) / len(correct) * abs(sum(y for _, y in g) / len(g) - sum(c for c, _ in g) / len(g))
               for g in groups if g)


def risk_coverage(confidence, correct):
    """([(coverage, risk)], [group sizes]) at the end of each group of equal confidence, most confident first."""
    confidence, correct = _check(confidence, correct)
    pairs = sorted(zip(confidence, correct), key=lambda p: -p[0])
    points, covered, errors, i = [], 0, 0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            errors += not pairs[j][1]
            j += 1
        covered = j
        points.append((covered / len(pairs), errors / covered, j - i))
        i = j
    return [(cov, risk) for cov, risk, _ in points], [size for _, _, size in points]


def aurc(confidence, correct):
    points, sizes = risk_coverage(confidence, correct)
    return sum(risk * size for (_, risk), size in zip(points, sizes)) / sum(sizes)
