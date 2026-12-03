"""Check that KATO is up and answering: ``python -m kato_tutorials.doctor``.

Waits for KATO if asked to (``--wait 120``), prints the version it reports, and
times one learn and one prediction on a throwaway node.
"""
from __future__ import annotations

import argparse
import sys
import time

import requests

from .client import KatoSession, kato_info, kato_url
from .runlog import pinned_kato_image

NODE = "kato_tutorials_doctor"


def wait_for_kato(seconds: float) -> dict | None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            return kato_info(timeout=5)
        except (requests.RequestException, ValueError):
            if time.monotonic() >= deadline:
                return None
            time.sleep(2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wait", type=float, default=0, help="seconds to wait for KATO to come up")
    args = parser.parse_args(argv)

    url = kato_url()
    info = wait_for_kato(args.wait)
    if info is None:
        print(f"KATO is not answering at {url}.")
        print("Start it from the repository root with:  docker compose up -d")
        print("Then check it with:                      docker compose ps")
        return 1

    pinned = pinned_kato_image()
    print(f"KATO {info.get('version')} is answering at {url}.")
    if pinned and not pinned.endswith(f":{info.get('version')}"):
        print(f"Note: docker-compose.yml pins {pinned}, but the server reports {info.get('version')}.")

    started = time.perf_counter()
    with KatoSession(NODE, recall_threshold=0.1) as kato:
        kato.clear_all()
        name = kato.learn_pattern([["hello"], ["world"]])
        answer = kato.predict([["hello"]])
        future = answer["predictions"][0]["future"] if answer["predictions"] else None
        kato.clear_all()
    elapsed = time.perf_counter() - started
    if future != [["world"]]:
        print(f"Unexpected prediction after learning {name}: {future!r}")
        return 1
    print(f"Learned one pattern and predicted from it in {elapsed:.2f} s. Ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
