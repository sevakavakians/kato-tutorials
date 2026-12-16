"""Lesson 3's recipe as plain functions, for the lessons that start from its knowledge base.

The notebook builds everything step by step and explains it. This file holds the
parts another lesson needs to start where Lesson 3 ended: the split, the quartile
edges inside each repayment-status group, the eight views, and the name and
fingerprint of the knowledge base. The notebook's section 13 checks that this
file builds exactly what the notebook built.

    import credit
    from kato_tutorials import KatoSession

    parts = credit.split(credit.load())
    edges = credit.view_edges(parts["learned"])
    expected = credit.knowledge_base(parts["learned"], edges)      # pattern name -> frequency
    with KatoSession(credit.NODE, recall_threshold=credit.RECALL_THRESHOLD) as session:
        if not credit.holds(session, expected):                    # start from Lesson 3's knowledge base, or
            credit.build(session, parts["learned"], edges)         # teach it again: about five minutes
    events = credit.whole(parts["test"], edges)                    # one event of 24 symbols per cardholder

Each row of the data is one cardholder. Data: Default of Credit Card Clients,
UCI Machine Learning Repository, CC BY 4.0. Yeh, I. (2009).
https://doi.org/10.24432/C55S3H. See data/README.md.
"""
from __future__ import annotations

import json
from collections import Counter
from hashlib import sha1, sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).parent / "data" / "default_of_credit_card_clients.csv"
NODE = "lesson03_views"            # the node name Lesson 3 leaves its eight-view knowledge base under
RECALL_THRESHOLD = 0.1             # KATO's default: with 24 symbols observed, a view votes when two or three of its three symbols match
YES, NO = "default|yes", "default|no"
PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]      # repayment status, September back to April
BILLS = [f"BILL_AMT{k}" for k in range(1, 7)]                     # bills, September back to April
PAID = [f"PAY_AMT{k}" for k in range(1, 7)]                       # payments, September back to April


def load(path: str | Path = DATA) -> pd.DataFrame:
    """The 30,000 cardholders, with the outcome column renamed to ``default``."""
    return pd.read_csv(path).rename(columns={"default payment next month": "default"})


def _sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return train_test_split(frame, train_size=n, random_state=seed, stratify=frame.default)[0]


def split(cardholders: pd.DataFrame) -> dict:
    """Lesson 3's split: 21,000 training and 9,000 test cardholders; 8,000 learned and 4,000 validation among the training ones."""
    train, test = train_test_split(cardholders, test_size=0.3, random_state=42, stratify=cardholders.default)
    learned = _sample(train, 8_000, 1)
    validation = _sample(train.drop(learned.index), 4_000, 2)
    return {"train": train, "test": test, "learned": learned, "validation": validation}


def labels(frame: pd.DataFrame) -> list:
    return [YES if defaulted else NO for defaulted in frame.default]


def bin_edges(values, bins: int = 4) -> np.ndarray:
    """The edges that cut ``values`` into ``bins`` groups of equal size: quartiles when ``bins`` is 4."""
    return np.unique(np.quantile(np.asarray(values, dtype=float), np.linspace(0, 1, bins + 1)[1:-1]))


def months_late(frame: pd.DataFrame) -> list:
    """How many of the six months have a repayment status of 1 or more; '4+' stands for four or more."""
    return ["4+" if n >= 4 else str(n) for n in (frame[PAY] >= 1).sum(axis=1)]


def status_group(frame: pd.DataFrame) -> np.ndarray:
    """Each cardholder's repayment-status group: the September status, with 3 standing for 3 or more."""
    return frame.PAY_0.clip(upper=3).to_numpy()


def highest_utilization(frame: pd.DataFrame) -> pd.Series:
    return frame[BILLS].max(axis=1) / frame.LIMIT_BAL


def share_paid(frame: pd.DataFrame) -> pd.Series:
    """The payments of May to September as a share of the bills of April to August; 9 when there was nothing to pay."""
    bills = frame[BILLS[1:]].clip(lower=0).sum(axis=1)
    return (frame[PAID[:5]].sum(axis=1) / bills.clip(lower=1)).where(bills > 0, 9.0)


#: The third symbol of each view. Every view also holds the latest status and the months late.
QUANTITIES = {
    "august_payment":      lambda frame: frame.PAY_AMT2,
    "average_utilization": lambda frame: frame[BILLS].mean(axis=1) / frame.LIMIT_BAL,
    "bill_trend":          lambda frame: (frame.BILL_AMT1 - frame.BILL_AMT6) / frame.LIMIT_BAL,
    "highest_utilization": highest_utilization,
    "share_paid":          share_paid,
    "latest_bill":         lambda frame: frame.BILL_AMT1,
    "largest_payment":     lambda frame: frame[PAID].max(axis=1),
    "headroom":            lambda frame: frame.LIMIT_BAL - frame.BILL_AMT1,
}


def view_edges(frame: pd.DataFrame, bins: int = 4, fewest: int = 16) -> dict:
    """Each quantity's quartile edges among the cardholders of ``frame`` (the learned ones) with the same September status.

    ``{quantity: {"everyone": edges, status group: edges, …}}``. A group of fewer than
    ``fewest`` cardholders, or one never seen, uses the edges over everyone.
    """
    groups, out = status_group(frame), {}
    for name, quantity in QUANTITIES.items():
        values = np.asarray(quantity(frame), dtype=float)
        out[name] = {"everyone": bin_edges(values, bins),
                     **{int(g): bin_edges(values[groups == g], bins) for g in np.unique(groups) if (groups == g).sum() >= fewest}}
    return out


def views(frame: pd.DataFrame, edges: dict) -> dict:
    """Each cardholder as eight views. A view is three symbols named ``view|field|value``."""
    status, late, groups, out = list(frame.PAY_0), months_late(frame), status_group(frame), {}
    for name, by_group in edges.items():
        values = np.asarray(QUANTITIES[name](frame), dtype=float)
        levels = [f"q{np.searchsorted(by_group.get(int(g), by_group['everyone']), v, side='right') + 1}" for v, g in zip(values, groups)]
        out[f"by_{name}"] = [[f"by_{name}|PAY_0|{s}", f"by_{name}|months_late|{m}", f"by_{name}|{name}|{level}"] for s, m, level in zip(status, late, levels)]
    return out


def whole(frame: pd.DataFrame, edges: dict) -> list:
    """A cardholder as KATO observes it: the 24 symbols of its eight views, in one event."""
    return [sum(parts, []) for parts in zip(*views(frame, edges).values())]


def patterns(frame: pd.DataFrame, edges: dict) -> dict:
    """What KATO learns: for each view, one pattern per cardholder, ``[the view's three symbols], [the label]``."""
    return {view: [[event, [label]] for event, label in zip(events, labels(frame))] for view, events in views(frame, edges).items()}


def pattern_name(events) -> str:
    """KATO's name for a pattern: ``PTRN|`` and the SHA-1 of its events, with the symbols of each event sorted."""
    return "PTRN|" + sha1(str([sorted(event) for event in events]).encode()).hexdigest()


def knowledge_base(frame: pd.DataFrame, edges: dict) -> Counter:
    """The knowledge base these cardholders make: each pattern's name, and how many times it is learned."""
    return Counter(pattern_name(pattern) for group in patterns(frame, edges).values() for pattern in group)


def fingerprint(knowledge: Counter) -> str:
    """One hash for a knowledge base: its pattern names and their frequencies."""
    return sha256(json.dumps(sorted(knowledge.items())).encode()).hexdigest()


def build(session, frame: pd.DataFrame, edges: dict) -> dict:
    """Empty the session's knowledge base and teach it the eight views of every cardholder in ``frame``. Returns the pattern names by view."""
    session.clear_all()
    return {view: session.learn_many(group) for view, group in patterns(frame, edges).items()}


def holds(session, knowledge: Counter) -> bool:
    """Whether the session's node holds exactly this knowledge base: the same patterns, each with the same frequency."""
    if session.pattern_count() != len(knowledge):
        return False
    try:
        return all(session.pattern(name)["frequency"] == count for name, count in knowledge.items())
    except Exception:
        return False
