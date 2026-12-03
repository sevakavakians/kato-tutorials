"""Tests run against a live KATO (``docker compose up -d``); they skip without one."""
import uuid

import pytest
import requests

from kato_tutorials import KatoSession, kato_info


@pytest.fixture(scope="session")
def kato_running():
    try:
        return kato_info(timeout=5)
    except (requests.RequestException, ValueError):
        pytest.skip("KATO is not running: start it with `docker compose up -d`")


@pytest.fixture
def kato(kato_running):
    """A session on a node of its own, erased afterwards."""
    session = KatoSession(f"test_{uuid.uuid4().hex[:12]}", recall_threshold=0.1)
    yield session
    session.clear_all()
    session.close()
