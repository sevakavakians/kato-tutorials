"""Reading an answer out of KATO's predictions response.

A classifier lesson stores each example as a pattern whose **last event is the
label**. After observing the features alone, the label is what KATO predicts
comes next. There are two ways to read it:

* ``answer_from_top``: the last event of ``future`` in the top prediction. One
  pattern answers, and you can open that pattern and see the example it holds.
* ``answer_from_vote``: the most probable entry of ``future_potentials``. Every
  matching pattern votes for its next event, weighted by ``e ** potential``.

Both return ``None`` when the ensemble is empty: KATO's "I don't know".

``vote_for`` reads the same vote as a score: the probability it gives one named
label. A lesson that needs a dial, such as a cut-off on a risk, reads that.
"""
from __future__ import annotations

from typing import Any


def _label(event: list) -> Any:
    return event[0] if len(event) == 1 else tuple(event)


def answer_from_top(response: dict) -> Any:
    """The label in the last event of the top prediction's ``future``."""
    predictions = response.get("predictions") or []
    if not predictions or not predictions[0].get("future"):
        return None
    return _label(predictions[0]["future"][-1])


def answer_from_vote(response: dict) -> Any:
    """The most probable next event across the whole ensemble."""
    potentials = response.get("future_potentials") or []
    if not potentials:
        return None
    return _label(potentials[0]["next_event"])


def vote_probability(response: dict) -> float | None:
    """The probability KATO gives its most probable next event."""
    potentials = response.get("future_potentials") or []
    return potentials[0]["probability"] if potentials else None


def vote_for(response: dict, label: Any) -> float | None:
    """The probability KATO's vote gives one named next event.

    ``0.0`` when patterns matched and none of them proposes ``label`` next;
    ``None`` when the ensemble is empty.
    """
    potentials = response.get("future_potentials") or []
    if not potentials:
        return None
    for entry in potentials:
        if _label(entry["next_event"]) == label:
            return entry["probability"]
    return 0.0
