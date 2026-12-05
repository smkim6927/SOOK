"""Matched public-notice snapshots for testing effective dates in text.

Gold is authored from the sampled world. Selectors receive only Snapshot, which
contains the question dates and dated public text available at the cutoff.
"""
from dataclasses import dataclass
from datetime import date, timedelta
from random import Random
from string import ascii_uppercase

from benchmarks.timelinegen.stories import PLACES

CONDITIONS = ("explicit", "relative", "linked", "followup")
EVENTS = ("dock inspection", "staff briefing", "floor survey", "shift handover", "safety review")
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight")
POLICY = ("Only signed orders assign a bay. Of the orders effective by the target date, "
          "choose the one with the latest effective date. Break ties by publication date. "
          "Drafts do not change the assignment. Calendar notes can date an order. "
          "Return the letter of the applicable signed order, or Z if none applies.")


@dataclass(frozen=True)
class Notice:
    id: str
    posted: date
    text: str


@dataclass(frozen=True)
class Snapshot:
    target: date
    cutoff: date
    notices: tuple[Notice, ...]

    def prompt(self):
        choices = {}
        lines = [POLICY]
        for letter, notice in zip(ascii_uppercase, self.notices):
            lines.append(f"{letter} (published {notice.posted}): {notice.text}")
            choices[letter] = notice.id
        lines.append(f"As known on {self.cutoff}, which order assigned the bay on {self.target}?")
        choices["Z"] = None
        return "\n".join(lines), choices


@dataclass(frozen=True)
class Case:
    family: int
    condition: str
    world: int
    probe: str
    snapshot: Snapshot
    gold: str | None


def make_family(family, seed):
    rng = Random(f"notice-text/{seed}/{family}")
    target = date(2021, 1, 1) + timedelta(days=rng.randrange(2000))
    day = timedelta(days=1)
    opening = target - rng.randint(10, 20) * day
    gap = rng.randint(3, 6)
    issued = target + gap * day
    old, new, alternate = rng.sample(PLACES, 3)
    first, update, followup, calendar, distractor = (f"m{n}" for n in rng.sample(range(1000, 9999), 5))
    event, other_event = rng.sample(EVENTS, 2)
    explicit = rng.choice(("from", "effective on"))
    relative = rng.choice(("days before this notice", "days prior to publication"))
    event_shift = rng.choice((-1, 1))
    event_word = "after" if event_shift > 0 else "before"
    initial = Notice(first, opening, f"Signed order. Use {old} bay from {opening}.")
    for condition in CONDITIONS:
        for world in (0, 1):
            effective = target - day if world == 0 else target + day
            notices = [initial]
            before_gold = first
            after_gold = update if world == 0 else first
            if condition == "explicit":
                start = f"{explicit} {effective}"
            elif condition == "relative":
                count = (issued - effective).days
                start = f"starting {NUMBERS[count]} {relative}"
            elif condition == "linked":
                start = f"starting the day {event_word} the {event}"
                anchor = effective - event_shift * day
                notices.extend([
                    Notice(calendar, issued + day, f"Calendar. The {event} took place on {anchor}."),
                    Notice(distractor, issued + day,
                           f"Calendar. The {other_event} took place on {target + 5 * day}."),
                ])
            else:
                # Before the follow-up, a signed relocation is already known. The worlds
                # differ only in whether the later, conflicting dispatch is signed or draft.
                common_start = target - day
                notices.append(Notice(update, issued - 2 * day, f"Signed order. Use {new} bay from {common_start}."))
                status = "Signed" if world == 0 else "Draft"
                notices.append(Notice(followup, issued, f"{status} order. Use {alternate} bay from {common_start}."))
                before_gold = update
                after_gold = followup if world == 0 else update
            if condition != "followup":
                notices.append(Notice(update, issued, f"Signed order. Use {new} bay {start}."))

            for probe, when, cutoff, gold in (
                ("before", target, issued - day, before_gold),
                ("after", target, issued + day, after_gold),
                ("unknown", opening - day, issued + day, None),
            ):
                visible = tuple(sorted((n for n in notices if n.posted <= cutoff), key=lambda n: n.id))
                yield Case(family, condition, world, probe, Snapshot(when, cutoff, visible), gold)
