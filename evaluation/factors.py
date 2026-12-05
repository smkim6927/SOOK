"""Which part of the Temporal Resolver's rule decides a query's gold record.

`valid_time`: keeping the records valid on the target day and taking the latest recorded one
already gives the gold, so neither correction links, condition specificity nor effective-day
order is needed. Otherwise the label is the first component whose removal from the full rule
changes the answer: `link` (drop `supersedes`), `condition` (ignore condition specificity),
`effective_date` (order by record time instead of effective day); `combined` if only removing
several at once does. Methods are scored per label so that a high total cannot hide that the
rare deciding cases are missed.
"""
from baselines.selectors import resolve

ABLATIONS = (("link", {"corrections": False}),
             ("condition", {"corrections": True, "specificity": False}),
             ("effective_date", {"corrections": True, "effective": False}))


def deciding_factor(records, query, gold):
    """`records` must be everything observed by `query.known_at`, not one method's store."""
    if resolve(records, query, corrections=True) != gold:
        return "unresolved"
    if resolve(records, query, corrections=False, specificity=False, effective=False) == gold:
        return "valid_time"
    for name, ablation in ABLATIONS:
        if resolve(records, query, **ablation) != gold:
            return name
    return "combined"
