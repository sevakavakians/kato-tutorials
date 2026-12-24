import pytest

from kato_tutorials import KatoError, KatoSession, Run, answer_from_top, answer_from_vote, ask_many, bare, prefixed, stable

ADELIE = [["island|Torgersen", "sex|male", "mass|3750"], ["species|Adelie"]]
GENTOO = [["island|Biscoe", "sex|male", "mass|5500"], ["species|Gentoo"]]


def test_learn_then_predict_names_the_pattern(kato):
    name = kato.learn_pattern(ADELIE)
    assert name.startswith("PTRN|") and len(bare(name)) == 40
    answer = kato.predict([ADELIE[0]])
    top = answer["predictions"][0]
    assert prefixed(top["name"]) == name
    assert top["future"] == [["species|Adelie"]]
    assert answer_from_top(answer) == "species|Adelie"
    assert answer_from_vote(answer) == "species|Adelie"


def test_symbols_are_sorted_inside_an_event(kato):
    kato.learn_pattern([["b", "c", "a"], ["z"]])
    assert kato.predict([["c", "a", "b"]])["predictions"][0]["present"] == [["a", "b", "c"]]


def test_same_events_give_the_same_name_and_count_up(kato):
    first = kato.learn_pattern(ADELIE)
    second = kato.learn_pattern(ADELIE)
    assert first == second
    assert kato.pattern(first)["frequency"] == 2
    assert kato.pattern_count() == 1


def test_nothing_shared_gives_an_empty_ensemble(kato):
    kato.learn_pattern(ADELIE)
    answer = kato.predict([["island|Ross", "mass|30000"]])
    assert answer["predictions"] == []
    assert answer["future_potentials"] == []
    assert answer["chance_posterior"] == 1.0
    assert answer_from_top(answer) is None and answer_from_vote(answer) is None


def test_predicting_does_not_learn(kato):
    kato.learn_pattern(ADELIE)
    kato.predict([GENTOO[0]])
    assert kato.pattern_count() == 1


def test_metadata_is_kept_with_the_pattern_and_does_not_change_its_name(kato):
    plain = kato.learn_pattern(ADELIE)
    tagged = kato.learn_pattern(ADELIE, metadata={"source_row": 7})
    assert plain == tagged
    assert kato.pattern(plain)["metadata"] == {"source_row": ["7"]}


def test_retire_hides_a_pattern_and_unretire_brings_it_back(kato):
    adelie = kato.learn_pattern(ADELIE)
    kato.learn_pattern(GENTOO)
    before = stable(kato.predict([ADELIE[0]]))
    assert kato.retire([adelie])["retired"] == [bare(adelie)]
    hidden = kato.predict([ADELIE[0]])
    assert bare(adelie) not in [p["name"] for p in hidden["predictions"]]
    assert kato.pattern(adelie)["retired"] is True
    with pytest.raises(KatoError) as refused:
        kato.learn_pattern(ADELIE)
    assert refused.value.status == 409
    assert kato.unretire([adelie])["un_retired"] == [bare(adelie)]
    assert stable(kato.predict([ADELIE[0]])) == before


def test_purge_erases_a_retired_pattern(kato):
    adelie = kato.learn_pattern(ADELIE)
    kato.learn_pattern(GENTOO)
    kato.retire([adelie])
    answer = kato.purge([adelie])
    assert answer["purged"] == [bare(adelie)] and answer["remaining"] == 0
    assert kato.pattern_count() == 1


def test_two_sessions_on_one_node_share_patterns_but_not_stm(kato):
    kato.learn_pattern(ADELIE)
    with KatoSession(kato.node_id, recall_threshold=0.1) as other:
        kato.clear_stm()
        kato.observe(ADELIE[0])
        assert other.stm() == []
        assert answer_from_top(other.predict([ADELIE[0]])) == "species|Adelie"


def test_a_node_setting_is_set_on_the_node(kato):
    """KATO 9.0: the order inside an event, and the vector settings, belong to the node."""
    assert kato.node_config()["sort_symbols"] is True
    kato.configure_node(sort_symbols=False)
    with KatoSession(kato.node_id) as other:
        assert other.node_config()["sort_symbols"] is False, "every session of the node shares it"
    kato.observe(["b", "c", "a"])
    assert kato.stm() == [["b", "c", "a"]]
    kato.configure_node(sort_symbols=None)
    assert kato.node_config()["sources"]["sort_symbols"] == "default"


def test_a_node_setting_sent_as_a_session_setting_is_refused_by_name(kato):
    with pytest.raises(KatoError) as refused:
        kato.configure(vector_search_limit=5)
    assert refused.value.status == 400 and refused.value.code == "INVALID_CONFIGURATION"
    assert "vector_search_limit" in refused.value.context["validation_errors"]


def test_learn_many_gives_the_same_knowledge_base_as_one_pattern_per_call(kato):
    patterns = [ADELIE, GENTOO, ADELIE, [["island|Dream", "sex|female", "mass|3500"], ["species|Chinstrap"]]]
    names = kato.learn_many(patterns, per_call=3)
    assert kato.config["max_pattern_length"] == 0 and kato.config["process_predictions"] is True
    assert kato.stm() == []
    with KatoSession(kato.node_id + "_one_by_one", recall_threshold=0.1) as other:
        try:
            assert names == [other.learn_pattern(p) for p in patterns]
            assert kato.pattern_count() == other.pattern_count() == 3
            assert kato.pattern(names[0])["frequency"] == other.pattern(names[0])["frequency"] == 2
            for features in (ADELIE[0], GENTOO[0], ["island|Dream", "mass|5500"]):
                assert stable(kato.predict([features])) == stable(other.predict([features]))
        finally:
            other.clear_all()


def test_learn_many_refuses_patterns_of_different_lengths(kato):
    with pytest.raises(ValueError):
        kato.learn_many([ADELIE, [["a"], ["b"], ["c"]]])
    assert kato.learn_many([]) == []


def test_ask_many_answers_in_order_and_as_predict_does(kato, tmp_path):
    kato.learn_many([ADELIE, GENTOO])
    asked = [[ADELIE[0]], [GENTOO[0]], [["island|Ross"]], [ADELIE[0]], [GENTOO[0]]]
    run = Run("test", tmp_path / "run.json")
    answers = ask_many(kato.node_id, asked, sessions=2, run=run, recall_threshold=0.1)
    assert [answer_from_top(a) for a in answers] == ["species|Adelie", "species|Gentoo", None, "species|Adelie", "species|Gentoo"]
    assert [stable(a) for a in answers] == [stable(kato.predict(events)) for events in asked]
    assert run.as_dict()["calls"]["by_kind"]["predictions"] == 5
    assert kato.pattern_count() == 2
    assert ask_many(kato.node_id, [], recall_threshold=0.1) == []
    assert ask_many(kato.node_id, asked, keep=answer_from_vote, recall_threshold=0.1)[1] == "species|Gentoo"


def test_ask_many_can_read_the_predictions_after_each_event(kato):
    kato.learn_pattern([["a"], ["b"], ["c"]])
    steps = ask_many(kato.node_id, [[["a"], ["b"]], [["a"]]], after_each_event=True, recall_threshold=0.1)
    assert [len(s) for s in steps] == [2, 1]
    assert steps[0][0]["predictions"][0]["future"] == [["b"], ["c"]]
    assert steps[0][1]["predictions"][0]["future"] == [["c"]]
    whole = ask_many(kato.node_id, [[["a"], ["b"]]], recall_threshold=0.1)[0]
    assert stable(whole) == stable(steps[0][1])
