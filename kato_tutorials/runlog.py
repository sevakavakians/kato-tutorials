"""The run file: a record of what a lesson notebook actually did.

The article and the video for a lesson are built from this file, so every number
they show comes from an executed run. A run file holds:

* ``environment``: the KATO version the server reported, the image tag pinned in
  ``docker-compose.yml``, Python and package versions;
* ``dataset`` and ``config``: what was learned from, and with which settings;
* ``beats``: named moments worth showing (a pattern, a prediction object, an
  empty ensemble), with KATO's full answer;
* ``metrics`` and ``tables``: every score the lesson reports;
* ``calls``: how many calls of each kind the notebook made to KATO.

``fingerprint()`` hashes the results (dataset, config, beats, metrics and tables)
with clocks and session ids left out. Two runs of the same notebook on the same
KATO release give the same fingerprint.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

SCHEMA = "kato-tutorials.run/1"
#: The parts of a run that are results. The fingerprint covers these.
_SECTIONS = ("dataset", "config", "beats", "metrics", "tables")

#: Fields that differ between two otherwise identical runs.
VOLATILE = {
    "session_id", "unique_id", "time", "time_ms", "ms", "elapsed_ms", "uptime_seconds",
    "created_at", "expires_at", "started_at", "finished_at", "timestamp", "worker_pid",
    "last_collection",
    "megabytes",        # the size of an answer on the wire: its clock fields vary in length
}
_PACKAGES = ("requests", "numpy", "pandas", "scikit-learn", "matplotlib", "poc-chart", "kato-tutorials")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stable(value: Any, digits: int | None = None) -> Any:
    """A copy of ``value`` without the fields that change from run to run.

    With ``digits``, floats are rounded to that many significant digits, so a
    difference in the last bits between two CPUs does not count as a difference.
    """
    if isinstance(value, dict):
        return {k: _stable(v, digits) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, (list, tuple)):
        return [_stable(v, digits) for v in value]
    if digits is not None and isinstance(value, float) and value == value and abs(value) != float("inf"):
        return float(f"{value:.{digits}g}")
    return value


def _jsonable(value: Any) -> Any:
    """Numpy and pandas scalars, tuples and sets as plain JSON values."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def pinned_kato_image(start: Path | None = None) -> str | None:
    """The KATO image tag in the nearest ``docker-compose.yml`` above ``start``."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        compose = folder / "docker-compose.yml"
        if compose.exists():
            match = re.search(r"image:\s*(ghcr\.io/sevakavakians/kato:\S+)", compose.read_text())
            if match:
                return match.group(1)
    return None


def _package_versions() -> dict:
    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            pass
    return versions


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Run:
    """Collects a lesson's steps and results, and writes them as one JSON file."""

    def __init__(self, lesson: str, path: str | Path, *, kato: dict | None = None):
        self.lesson = lesson
        self.path = Path(path)
        self.started_at = _now()
        self.environment = {
            "kato_version_reported": (kato or {}).get("version"),
            "kato_image_pinned": pinned_kato_image(self.path.parent),
            "python": platform.python_version(),
            "packages": _package_versions(),
        }
        self.dataset: dict = {}
        self.config: dict = {}
        self.beats: dict[str, dict] = {}
        self.metrics: list[dict] = []
        self.tables: dict[str, list] = {}
        self._calls: Counter = Counter()
        self._call_ms: Counter = Counter()

    # -- filled in by KatoSession ----------------------------------------

    def call(self, kind: str, request: Any, response: Any, elapsed_ms: float, status: int = 200) -> None:
        """Count one call to KATO. Full answers are kept only for named beats."""
        self._calls[kind] += 1
        self._call_ms[kind] += elapsed_ms

    def add_calls(self, counts: Any, elapsed_ms: Any) -> None:
        """Add calls counted elsewhere, such as by the sessions of ``ask_many``."""
        self._calls.update(counts)
        self._call_ms.update(elapsed_ms)

    # -- filled in by the notebook ---------------------------------------

    def beat(self, name: str, title: str = "", **data: Any) -> None:
        """Keep a named moment of the lesson, with KATO's full answer."""
        if name in self.beats:
            raise ValueError(f"beat {name!r} is already recorded")
        self.beats[name] = {"title": title, **_jsonable(data)}

    def metric(self, name: str, value: Any, **context: Any) -> None:
        """Keep one reported number, with the context needed to quote it."""
        self.metrics.append({"name": name, "value": _jsonable(value), **_jsonable(context)})

    def table(self, name: str, rows: Any) -> None:
        """Keep a table of results: a list of dicts, or a pandas DataFrame."""
        if hasattr(rows, "to_dict"):
            rows = rows.to_dict(orient="records")
        self.tables[name] = _jsonable(list(rows))

    # -- output -----------------------------------------------------------

    def as_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "lesson": self.lesson,
            "started_at": self.started_at,
            "finished_at": _now(),
            "environment": self.environment,
            "dataset": _jsonable(self.dataset),
            "config": _jsonable(self.config),
            "beats": self.beats,
            "metrics": self.metrics,
            "tables": self.tables,
            "calls": {
                "total": sum(self._calls.values()),
                "by_kind": dict(sorted(self._calls.items())),
                "elapsed_ms": {k: round(v, 1) for k, v in sorted(self._call_ms.items())},
            },
        }

    def fingerprint(self) -> str:
        """SHA-256 of the run's results, with clocks and session ids left out.

        Floats are compared to 10 significant digits.
        """
        content = self.as_dict()
        return _digest({key: _stable(content[key], digits=10) for key in _SECTIONS})

    def section_fingerprints(self) -> dict:
        """One fingerprint per part of the results, to see where two runs differ."""
        content = self.as_dict()
        return {key: _digest(_stable(content[key], digits=10)) for key in _SECTIONS}

    def save(self) -> Path:
        content = self.as_dict()
        content["fingerprint"] = self.fingerprint()
        content["section_fingerprints"] = self.section_fingerprints()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(content, indent=2, sort_keys=False, ensure_ascii=False) + "\n")
        return self.path


def stable(value: Any) -> Any:
    """Public form of the volatile-field filter: compare two KATO answers with it."""
    return _stable(value)
