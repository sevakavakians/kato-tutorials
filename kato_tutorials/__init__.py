"""Helpers for the lessons of "Beyond the Next Token: KATO Series".

    from kato_tutorials import KatoSession, Run

``KatoSession`` is a thin client for KATO's REST API. ``Run`` records what a
lesson did, so the article and the video quote only numbers from an executed run.
"""
from .client import KatoError, KatoSession, as_observation, ask_many, bare, kato_info, kato_url, prefixed
from .evaluate import per_class, selective_scores
from .readout import answer_from_top, answer_from_vote, predictions_sharing, vote_at_temperature, vote_for, vote_probability
from .runlog import Run, file_sha256, pinned_kato_image, stable
from .style import use_lesson_style

__version__ = "0.1.0"

__all__ = [
    "KatoError", "KatoSession", "Run", "answer_from_top", "answer_from_vote", "as_observation",
    "ask_many", "bare", "file_sha256", "kato_info", "kato_url", "per_class", "pinned_kato_image",
    "predictions_sharing", "prefixed", "selective_scores", "stable", "use_lesson_style", "vote_at_temperature",
    "vote_for", "vote_probability",
]
