"""Record lists and deterministic split utility for MIT-BIH Arrhythmia DB."""

from __future__ import annotations

import random
from typing import Iterable, List, Sequence, Tuple


SAMPLE_RECORDS: List[str] = [
    "100",
    "101",
    "103",
    "105",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "200",
    "201",
    "202",
    "207",
    "208",
    "209",
    "210",
    "213",
    "214",
]


# MIT-BIH Arrhythmia DB (48 records)
ALL_RECORDS: List[str] = [
    "100",
    "101",
    "102",
    "103",
    "104",
    "105",
    "106",
    "107",
    "108",
    "109",
    "111",
    "112",
    "113",
    "114",
    "115",
    "116",
    "117",
    "118",
    "119",
    "121",
    "122",
    "123",
    "124",
    "200",
    "201",
    "202",
    "203",
    "205",
    "207",
    "208",
    "209",
    "210",
    "212",
    "213",
    "214",
    "215",
    "217",
    "219",
    "220",
    "221",
    "222",
    "223",
    "228",
    "230",
    "231",
    "232",
    "233",
    "234",
]


def make_record_split(
    records: Sequence[str], test_ratio: float = 0.3, seed: int = 42
) -> Tuple[List[str], List[str]]:
    """Create deterministic record-level train/test split."""
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be in (0, 1).")

    recs = list(records)
    if len(recs) < 2:
        raise ValueError("Need at least 2 records to split.")

    rng = random.Random(seed)
    rng.shuffle(recs)

    n_test = max(1, int(round(len(recs) * test_ratio)))
    n_test = min(n_test, len(recs) - 1)

    test_recs = sorted(recs[:n_test], key=int)
    train_recs = sorted(recs[n_test:], key=int)
    return train_recs, test_recs


def parse_records_csv(csv_text: str) -> List[str]:
    """Parse comma-separated record ids like '100,101,103'."""
    items = [x.strip() for x in csv_text.split(",")]
    records = [x for x in items if x]
    if not records:
        raise ValueError("No records parsed from --records.")
    return records

