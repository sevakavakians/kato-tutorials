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

``vote_at_temperature`` is a second model of the ensemble. It is KATO's own vote
with every ``potential`` divided by a temperature first, so that more predictions
share the vote. ``predictions_sharing`` says how many share it.
"""
from __future__ import annotations

import math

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


def _weights(response: dict, temperature: float) -> list[float]:
    """Each prediction's weight in a vote at ``temperature``: e ** (potential / temperature), largest set to 1."""
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")
    potentials = [prediction["potential"] for prediction in response.get("predictions") or []]
    top = max(potentials, default=0.0)
    return [math.exp((potential - top) / temperature) for potential in potentials]


def vote_at_temperature(response: dict, label: Any, temperature: float = 1.0) -> float | None:
    """The probability of one named next event when the vote is taken at a temperature.

    KATO's own vote weighs each prediction by ``e ** potential``. Here the weight
    is ``e ** (potential / temperature)``. At temperature 1 this is KATO's own
    vote; above 1 the vote is flatter, and more predictions share it.

    It is computed from the predictions in ``response``, so it covers the whole
    ensemble only if the session's ``max_predictions`` let all of it through.
    As in ``future_potentials``, the next event of a prediction is the first
    event of its ``future``, and a prediction with no future counts in the total.

    ``None`` when the ensemble is empty.
    """
    predictions = response.get("predictions") or []
    if not predictions:
        return None
    weights = _weights(response, temperature)
    said = sum(w for w, p in zip(weights, predictions) if p.get("future") and _label(p["future"][0]) == label)
    return said / sum(weights)


def predictions_sharing(response: dict, temperature: float = 1.0) -> float | None:
    """How many predictions effectively share the vote at ``temperature``.

    One divided by the sum of the squared shares: 1.0 when a single prediction
    holds the whole vote, and n when n predictions hold equal parts of it.
    ``None`` when the ensemble is empty.
    """
    weights = _weights(response, temperature)
    if not weights:
        return None
    total = sum(weights)
    return 1.0 / sum((w / total) ** 2 for w in weights)
