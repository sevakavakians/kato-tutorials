import json

import pytest

from kato_tutorials import (
    Run, answer_from_top, answer_from_vote, per_class, predictions_sharing, selective_scores, vote_at_temperature, vote_for,
    vote_probability,
)


def test_selective_scores_keep_abstentions_apart():
    scores = selective_scores(["a", "a", "b", "b"], ["a", None, "b", "a"])
    assert scores["answered"] == 3 and scores["abstained"] == 1 and scores["correct"] == 2
    assert scores["coverage"] == 0.75 and scores["accuracy"] == 0.5
    assert scores["precision_when_answered"] == pytest.approx(2 / 3)
    assert scores["accuracy"] == pytest.approx(scores["coverage"] * scores["precision_when_answered"])


def test_per_class_counts_an_abstention_against_recall_only():
    rows = {r["class"]: r for r in per_class(["a", "a", "b", "b"], ["a", None, "b", "a"])}
    assert rows["a"]["tp"] == 1 and rows["a"]["fp"] == 1 and rows["a"]["abstained"] == 1
    assert rows["a"]["recall"] == 0.5 and rows["a"]["precision"] == 0.5
    assert rows["b"]["recall"] == 0.5 and rows["b"]["precision"] == 1.0


def test_readouts_on_an_empty_ensemble():
    empty = {"predictions": [], "future_potentials": [], "chance_posterior": 1.0}
    assert answer_from_top(empty) is None and answer_from_vote(empty) is None and vote_probability(empty) is None


def test_readouts_take_the_last_future_event_and_the_top_vote():
    answer = {
        "predictions": [{"future": [["step"], ["label|x"]]}],
        "future_potentials": [{"next_event": ["label|y"], "probability": 0.6, "supporting_patterns": 2}],
    }
    assert answer_from_top(answer) == "label|x"
    assert answer_from_vote(answer) == "label|y" and vote_probability(answer) == 0.6


def test_run_fingerprint_ignores_clocks_and_session_ids(tmp_path):
    def make(session_id, ms):
        run = Run("lesson", tmp_path / f"{session_id}.json", kato={"version": "7.2.1"})
        run.call("observe", {}, {}, ms)
        run.beat("first", "A prediction", response={"session_id": session_id, "time": ms, "predictions": [{"name": "abc"}]})
        run.metric("accuracy", 0.5, split="test")
        run.metric("whole_answer", 1200, unit="predictions", megabytes=ms / 2, ms=ms)        # sizes and clocks are kept, not hashed
        return run

    one, two = make("session-1", 3.0), make("session-2", 9.0)
    assert one.fingerprint() == two.fingerprint()
    two.metric("accuracy", 0.6, split="test")
    assert one.fingerprint() != two.fingerprint()
    saved = json.loads(one.save().read_text())
    assert saved["fingerprint"] == one.fingerprint() and saved["calls"]["by_kind"] == {"observe": 1}


def test_a_beat_name_is_used_once(tmp_path):
    run = Run("lesson", tmp_path / "run.json")
    run.beat("first")
    with pytest.raises(ValueError):
        run.beat("first")


def test_vote_for_reads_one_label_from_the_vote():
    answer = {"future_potentials": [{"next_event": ["default|no"], "probability": 0.7}, {"next_event": ["default|yes"], "probability": 0.3}]}
    assert vote_for(answer, "default|yes") == 0.3 and vote_for(answer, "default|no") == 0.7
    assert vote_for(answer, "default|maybe") == 0.0
    assert vote_for({"future_potentials": []}, "default|yes") is None


def _ensemble():
    import math
    potentials = {"a": 10.0, "b": 8.0, "c": 8.0}
    total = sum(math.exp(p) for p in potentials.values())
    predictions = [{"name": "a", "potential": 10.0, "future": [["default|yes"]]}, {"name": "b", "potential": 8.0, "future": [["default|no"]]},
                   {"name": "c", "potential": 8.0, "future": []}]
    own = [{"next_event": ["default|yes"], "probability": math.exp(10.0) / total}, {"next_event": ["default|no"], "probability": math.exp(8.0) / total}]
    return {"predictions": predictions, "future_potentials": own}


def test_vote_at_temperature_one_is_katos_own_vote():
    answer = _ensemble()
    assert abs(vote_at_temperature(answer, "default|yes") - vote_for(answer, "default|yes")) < 1e-12
    assert abs(vote_at_temperature(answer, "default|no", 1.0) - vote_for(answer, "default|no")) < 1e-12
    assert vote_at_temperature(answer, "default|maybe") == 0.0
    assert vote_at_temperature({"predictions": []}, "default|yes") is None and predictions_sharing({"predictions": []}) is None


def test_a_higher_temperature_flattens_the_vote():
    import math
    answer = _ensemble()
    votes = [vote_at_temperature(answer, "default|yes", t) for t in (1, 2, 6, 1000)]
    assert votes == sorted(votes, reverse=True) and abs(votes[-1] - 1 / 3) < 1e-3          # three predictions, in the end one third each
    assert abs(vote_at_temperature(answer, "default|yes", 2) - math.e / (math.e + 2)) < 1e-12
    sharing = [predictions_sharing(answer, t) for t in (1, 6, 1000)]
    assert sharing == sorted(sharing) and 1.0 < sharing[0] < 2.0 and abs(sharing[-1] - 3.0) < 1e-3
    try:
        vote_at_temperature(answer, "default|yes", 0)
    except ValueError:
        pass
    else:
        raise AssertionError("a temperature of 0 must be refused")
