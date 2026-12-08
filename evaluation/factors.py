"""Which part of the Temporal Resolver's rule decides a query's gold record.

`valid_time`: keeping the records valid on the target day and taking the latest recorded one
already gives the gold, so no other part of the rule is needed. Otherwise the label is the first
component whose removal from the full rule changes the answer: `link` (drop `supersedes`),
`condition` (ignore condition specificity), `effective_date` (order by record time instead of
effective day), `status` (count drafts as in force), `anchor` (count an event-dated start before
the event's record is known); `combined` if only removing several at once does. `abstain` marks queries whose gold is "no record applies". Methods are
scored per label so that a high total cannot hide that the rare deciding cases are missed.

The labels describe the structured rule, not a reader: on notice data, a reader that misses a
correction link can fail a `valid_time` query (the shortcut works on true fields, not on the
reader's), so reader errors are attributed by the fields it misread, not by these labels.
"""
from baselines.selectors import resolve

ABLATIONS = (("link", {"corrections": False}),
             ("condition", {"corrections": True, "specificity": False}),
             ("effective_date", {"corrections": True, "effective": False}),
             ("status", {"corrections": True, "status": False}),
             ("anchor", {"corrections": True, "anchors": False}))
SHORTCUT = {"corrections": False, "specificity": False, "effective": False, "status": False, "anchors": False}


def deciding_factor(records, query, gold):
    """`records` must be everything observed by `query.known_at`, not one method's store."""
    if resolve(records, query, corrections=True) != gold:
        return "unresolved"
    if gold is None:
        return "abstain"
    if resolve(records, query, **SHORTCUT) == gold:
        return "valid_time"
    for name, ablation in ABLATIONS:
        if resolve(records, query, **ablation) != gold:
            return name
    return "combined"
