"""A thin client for KATO's REST API, written for the lessons.

Every method named after an endpoint is exactly one HTTP call and returns KATO's
JSON answer unchanged, so what a notebook prints is what the server sent. Two
methods, ``learn_pattern`` and ``predict``, are short named sequences of those
calls, because every lesson repeats them. ``learn_many`` and ``ask_many`` do the
same two jobs for thousands of patterns and observations, in fewer calls and on
more than one session.

The lessons also show each endpoint once as a raw ``requests`` call. Nothing
here hides anything: read this file top to bottom in five minutes.

KATO's address comes from the ``KATO_URL`` environment variable and defaults to
``http://localhost:8000``.
"""
from __future__ import annotations

import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable, Mapping, Sequence, Union
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_URL = "http://localhost:8000"

#: An event is a list of symbols, or a full observation with any of the keys
#: ``strings``, ``vectors``, ``emotives`` and ``metadata``.
Event = Union[Sequence[str], Mapping[str, Any]]


def kato_url() -> str:
    """Where KATO is: ``$KATO_URL``, or ``http://localhost:8000``."""
    return os.environ.get("KATO_URL", DEFAULT_URL).rstrip("/")


def bare(pattern_name: str) -> str:
    """``PTRN|7729…`` -> ``7729…``. Predictions report the bare SHA-1."""
    return pattern_name.split("|", 1)[1] if pattern_name.startswith("PTRN|") else pattern_name


def prefixed(pattern_name: str) -> str:
    """``7729…`` -> ``PTRN|7729…``, the form KATO prints for people."""
    return pattern_name if pattern_name.startswith("PTRN|") else f"PTRN|{pattern_name}"


class KatoError(RuntimeError):
    """KATO answered with an error status. ``detail`` holds its JSON answer.

    KATO's error answer is ``{"error": {"code", "message", "context"}}``:
    ``code`` is the stable name to branch on (``INVALID_CONFIGURATION``,
    ``SESSION_NOT_FOUND``, ``RETIRED_PATTERN``, ...), ``message`` is for a
    person and ``context`` says what the error is about.
    """

    def __init__(self, status: int, detail: Any, method: str, path: str):
        self.status, self.detail, self.method, self.path = status, detail, method, path
        error = detail.get("error") if isinstance(detail, Mapping) else None
        error = error if isinstance(error, Mapping) else {}
        self.code: str | None = error.get("code")
        self.message: str | None = error.get("message")
        self.context: dict = dict(error.get("context") or {})
        super().__init__(f"{method} {path} -> HTTP {status}: {detail}")


def _http(base_url: str) -> requests.Session:
    http = requests.Session()
    # Retry only when no connection could be made, so a request that may have
    # reached KATO (a learn, say) is never sent twice.
    retry = Retry(total=None, connect=3, read=0, status=0, other=0, backoff_factor=0.5)
    http.mount("http://", HTTPAdapter(max_retries=retry))
    http.mount("https://", HTTPAdapter(max_retries=retry))
    host = urlparse(base_url).hostname or ""
    if host in {"localhost", "127.0.0.1", "::1"} or "." not in host:
        # A KATO on this machine or in this Compose network: never via a proxy.
        http.trust_env = False
    return http


def kato_info(base_url: str | None = None, timeout: float = 10) -> dict:
    """KATO's own description of itself (``GET /``), including its version."""
    base_url = (base_url or kato_url()).rstrip("/")
    answer = _http(base_url).get(f"{base_url}/", timeout=timeout)
    answer.raise_for_status()
    return answer.json()


def as_observation(event: Event) -> dict:
    """Turn a list of symbols, or a partial observation, into a full one."""
    if isinstance(event, Mapping):
        unknown = set(event) - {"strings", "vectors", "emotives", "metadata"}
        if unknown:
            raise ValueError(f"unknown observation keys: {sorted(unknown)}")
        return {
            "strings": list(event.get("strings", [])),
            "vectors": [list(v) for v in event.get("vectors", [])],
            "emotives": dict(event.get("emotives", {})),
            "metadata": dict(event.get("metadata", {})),
        }
    if isinstance(event, str):
        raise TypeError("an event is a list of symbols, not one string")
    return {"strings": list(event), "vectors": [], "emotives": {}, "metadata": {}}


class KatoSession:
    """One KATO session on one node.

    A *node* is a knowledge base: everything learned under a ``node_id`` stays
    there and is shared by every session on that node. A *session* is a working
    context on a node: it holds the short-term memory (STM) and the
    configuration, and it expires.

    >>> kato = KatoSession("demo", recall_threshold=0.1)
    >>> name = kato.learn_pattern([["hello"], ["world"]])
    >>> kato.predict([["hello"]])["predictions"][0]["future"]
    [['world']]
    """

    def __init__(
        self,
        node_id: str,
        *,
        base_url: str | None = None,
        run: Any = None,
        timeout: float = 120,
        **config: Any,
    ):
        self.base_url = (base_url or kato_url()).rstrip("/")
        self.node_id = node_id
        self.run = run
        self.timeout = timeout
        self.http = _http(self.base_url)
        answer = self._call("POST", "/sessions", {"node_id": node_id, "config": config}, log="create_session")
        self.session_id: str = answer["session_id"]
        self.config: dict = answer.get("session_config", {})

    # -- plumbing ---------------------------------------------------------

    def _call(self, method: str, path: str, body: Any = None, *, params: Any = None, log: str | None = None) -> dict:
        started = time.perf_counter()
        answer = self.http.request(
            method, f"{self.base_url}{path}", json=body, params=params, timeout=self.timeout
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        try:
            payload = answer.json()
        except ValueError:
            payload = {"text": answer.text}
        if self.run is not None and log:
            self.run.call(log, body if body is not None else params, payload, elapsed_ms, status=answer.status_code)
        if answer.status_code >= 400:
            raise KatoError(answer.status_code, payload, method, path)
        return payload

    def _session(self, method: str, path: str, body: Any = None, *, log: str | None = None) -> dict:
        return self._call(method, f"/sessions/{self.session_id}{path}", body, log=log)

    def __enter__(self) -> "KatoSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"KatoSession(node_id={self.node_id!r}, session_id={self.session_id!r})"

    # -- one method per endpoint -----------------------------------------

    def configure(self, **config: Any) -> dict:
        """``POST /sessions/{id}/config``: change this session's configuration.

        Only session settings are accepted. A node setting (``sort_symbols``,
        ``vector_event_mode``, ``vector_search_limit``, ``max_persistence``)
        is set with ``configure_node``; KATO refuses it, and any key that is
        not a setting, with a 400 naming the key.
        """
        answer = self._session("POST", "/config", {"config": config}, log="configure")
        self.config.update(config)
        return answer

    def node_config(self) -> dict:
        """``GET /sessions/{id}/node-config``: the settings of this session's **node**.

        ``max_persistence``, ``sort_symbols``, ``vector_event_mode`` and
        ``vector_search_limit``, shared by every session on the node because
        they decide what the node stores; ``sources`` says, per setting,
        whether the node set it or uses KATO's default.
        """
        return self._session("GET", "/node-config", log="node_config")

    def configure_node(self, **settings: Any) -> dict:
        """``POST /sessions/{id}/node-config``: change settings of this session's **node**.

        Only the settings given change; ``None`` puts one back to KATO's
        default. Node-wide and lasting: every session on the same ``node_id``
        uses them, and they outlive the session and ``clear_all``.
        """
        return self._session("POST", "/node-config", settings, log="configure_node")

    def observe(
        self,
        strings: Iterable[str] = (),
        *,
        vectors: Iterable[Sequence[float]] = (),
        emotives: Mapping[str, float] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict:
        """``POST /sessions/{id}/observe``: add one event to the STM."""
        body = as_observation({"strings": strings, "vectors": vectors, "emotives": emotives or {}, "metadata": metadata or {}})
        return self._session("POST", "/observe", body, log="observe")

    def observe_sequence(self, events: Iterable[Event], *, learn_at_end: bool = False) -> dict:
        """``POST /sessions/{id}/observe-sequence``: several events in one call."""
        body = {"observations": [as_observation(e) for e in events], "learn_at_end": learn_at_end}
        return self._session("POST", "/observe-sequence", body, log="observe_sequence")

    def learn(self) -> dict:
        """``POST /sessions/{id}/learn``: store the STM as a pattern, then empty it."""
        return self._session("POST", "/learn", {}, log="learn")

    def predictions(self) -> dict:
        """``GET /sessions/{id}/predictions``: the ensemble for the current STM."""
        return self._session("GET", "/predictions", log="predictions")

    def stm(self) -> list:
        """``GET /sessions/{id}/stm``: the short-term memory, a list of events."""
        return self._session("GET", "/stm", log="stm")["stm"]

    def clear_stm(self) -> dict:
        """``POST /sessions/{id}/clear-stm``: empty the STM. Learned patterns stay."""
        return self._session("POST", "/clear-stm", {}, log="clear_stm")

    def clear_all(self) -> dict:
        """``POST /sessions/{id}/clear-all``: erase everything this **node** learned.

        Node-wide and destructive: every session on the same ``node_id`` loses
        the patterns too.
        """
        return self._session("POST", "/clear-all", {}, log="clear_all")

    def finalize_training(self) -> dict:
        """``POST /sessions/{id}/finalize-training``: precompute pattern statistics."""
        return self._session("POST", "/finalize-training", {}, log="finalize_training")

    def retire(self, pattern_names: Iterable[str]) -> dict:
        """``POST /sessions/{id}/patterns/retire``: hide patterns from every prediction.

        Reversible. The learned rows stay where they are.
        """
        return self._session("POST", "/patterns/retire", {"pattern_ids": [bare(n) for n in pattern_names]}, log="retire")

    def unretire(self, pattern_names: Iterable[str]) -> dict:
        """``POST /sessions/{id}/patterns/un-retire``: undo a retirement."""
        return self._session("POST", "/patterns/un-retire", {"pattern_ids": [bare(n) for n in pattern_names]}, log="unretire")

    def purge(self, pattern_names: Iterable[str] | None = None) -> dict:
        """``POST /sessions/{id}/patterns/purge``: erase retired patterns. Irreversible."""
        body = {} if pattern_names is None else {"pattern_ids": [bare(n) for n in pattern_names]}
        return self._session("POST", "/patterns/purge", body, log="purge")

    def pattern(self, pattern_name: str) -> dict:
        """``GET /pattern/{name}``: one learned pattern, by name.

        Returns the pattern record itself: ``name``, ``pattern_data`` (its
        events), ``frequency``, ``emotives``, ``metadata`` and ``retired``.
        KATO wraps that record in two envelopes; this is the one place the
        helper unwraps an answer.
        """
        answer = self._call("GET", f"/pattern/{bare(pattern_name)}", params={"node_id": self.node_id}, log="pattern")
        record = answer["pattern"]
        return record.get("pattern", record)

    def pattern_count(self) -> int:
        """``GET /patterns/count``: how many patterns this node holds."""
        answer = self._call("GET", "/patterns/count", params={"node_id": self.node_id}, log="pattern_count")
        return answer["pattern_count"]

    def close(self) -> None:
        """``DELETE /sessions/{id}``: end the session. Learned patterns stay."""
        try:
            self._session("DELETE", "", log="close_session")
        except (KatoError, requests.RequestException):
            pass

    # -- the two sequences every lesson repeats --------------------------

    def learn_pattern(
        self,
        events: Iterable[Event],
        *,
        emotives: Mapping[str, float] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Empty the STM, observe ``events`` in order, learn them as one pattern.

        ``emotives`` and ``metadata`` are attached to the learned pattern.
        Returns the pattern's name, ``PTRN|<sha1>``.
        """
        observations = [as_observation(e) for e in events]
        if not observations:
            raise ValueError("a pattern needs at least one event")
        if emotives:
            observations[0]["emotives"] = {**observations[0]["emotives"], **emotives}
        if metadata:
            observations[0]["metadata"] = {**observations[0]["metadata"], **metadata}
        self.clear_stm()
        answer = self._session(
            "POST", "/observe-sequence", {"observations": observations, "learn_at_end": True}, log="learn_pattern"
        )
        return answer["final_learned_pattern"]

    def learn_many(self, patterns: Iterable[Sequence[Event]], *, per_call: int = 300) -> list[str]:
        """Learn many patterns that have the same number of events, a few hundred per call.

        KATO learns by itself whenever its STM reaches ``max_pattern_length``
        events. With that set to the patterns' length and ``stm_mode`` ``CLEAR``,
        one ``observe-sequence`` call that carries the events of many patterns,
        end to end, learns each pattern in turn. The knowledge base is the same
        as from ``learn_pattern`` called once per pattern. It takes fewer calls.

        Returns the name of each learned pattern, ``PTRN|<sha1>``, in order.
        The session's ``max_pattern_length``, ``stm_mode`` and
        ``process_predictions`` are put back afterwards.
        """
        patterns = [[as_observation(e) for e in pattern] for pattern in patterns]
        if not patterns:
            return []
        length = len(patterns[0])
        if length == 0 or any(len(pattern) != length for pattern in patterns):
            raise ValueError("learn_many needs patterns that all have the same number of events, at least one")
        before = {key: self.config.get(key, default) for key, default in
                  (("max_pattern_length", 0), ("stm_mode", "CLEAR"), ("process_predictions", True))}
        self.clear_stm()
        self.configure(max_pattern_length=length, stm_mode="CLEAR", process_predictions=False)
        names: list[str] = []
        try:
            for start in range(0, len(patterns), per_call):
                part = patterns[start:start + per_call]
                body = {"observations": [event for pattern in part for event in pattern], "learn_at_end": False}
                answer = self._session("POST", "/observe-sequence", body, log="learn_many")
                learned = answer.get("auto_learned_patterns", [])
                if len(learned) != len(part) or answer.get("auto_learn_refused_patterns"):
                    raise KatoError(200, {"learned": len(learned), "expected": len(part),
                                          "refused": answer.get("auto_learn_refused_patterns")}, "POST", "/observe-sequence")
                names.extend(learned)
        finally:
            self.configure(**before)
        return names

    def predict(self, events: Iterable[Event]) -> dict:
        """Empty the STM, observe ``events`` in order, return the predictions.

        Nothing is learned. The answer is KATO's predictions response:
        ``predictions`` (the ranked ensemble), ``future_potentials``,
        ``ends_here`` and ``chance_posterior``.
        """
        self.clear_stm()
        for event in events:
            self._session("POST", "/observe", as_observation(event), log="observe")
        return self.predictions()


class _Tally:
    """Counts one worker's calls. ``ask_many`` adds them to the run when the worker is done."""

    def __init__(self) -> None:
        self.calls: Counter = Counter()
        self.ms: Counter = Counter()

    def call(self, kind: str, request: Any, response: Any, elapsed_ms: float, status: int = 200) -> None:
        self.calls[kind] += 1
        self.ms[kind] += elapsed_ms


def ask_many(
    node_id: str,
    observations: Sequence[Sequence[Event]],
    *,
    sessions: int = 2,
    after_each_event: bool = False,
    keep: Callable[[dict], Any] | None = None,
    run: Any = None,
    base_url: str | None = None,
    **config: Any,
) -> list:
    """Ask KATO about many observations, on several sessions at once.

    Each observation is a list of events. For each one a session empties its
    STM, observes the events and reads the predictions, as ``predict`` does.
    With ``after_each_event`` the predictions are read after every event, and
    the answer for an observation is a list with one response per event.

    The sessions are opened with ``process_predictions`` off: KATO then computes
    an ensemble once, when it is asked for, and not also while it observes.
    The answers are the same and arrive sooner. Nothing is learned. Answers come
    back in the order asked. ``keep`` is applied to each response as it arrives,
    for when only a part of it is needed.
    """
    observations = list(observations)
    keep = keep or (lambda response: response)
    workers = max(1, min(sessions, len(observations)))
    parts = [range(k, len(observations), workers) for k in range(workers)]

    def work(part: range) -> tuple[list, _Tally]:
        tally = _Tally()
        answers = []
        with KatoSession(node_id, base_url=base_url, run=tally, **{"process_predictions": False, **config}) as session:
            for i in part:
                events = [as_observation(e) for e in observations[i]]
                session.clear_stm()
                if after_each_event:
                    steps = []
                    for event in events:
                        session._session("POST", "/observe", event, log="observe")
                        steps.append(keep(session.predictions()))
                    answers.append(steps)
                else:
                    if len(events) == 1:
                        session._session("POST", "/observe", events[0], log="observe")
                    else:
                        session.observe_sequence(events)
                    answers.append(keep(session.predictions()))
        return answers, tally

    if not observations:
        return []
    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(work, parts))
    out: list = [None] * len(observations)
    for part, (answers, tally) in zip(parts, done):
        for i, answer in zip(part, answers):
            out[i] = answer
        if run is not None:
            run.add_calls(tally.calls, tally.ms)
    return out
