"""Download MIT-BIH Arrhythmia records only.

Usage examples:
  python scripts/download_mitdb.py --subset sample
  python scripts/download_mitdb.py --subset all
  python scripts/download_mitdb.py --subset custom --records 100,101,103,105
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import wfdb

import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs.records import ALL_RECORDS, SAMPLE_RECORDS, make_record_split, parse_records_csv


def resolve_records(subset: str, records_csv: str | None) -> List[str]:
    if subset == "sample":
        return SAMPLE_RECORDS
    if subset == "all":
        return ALL_RECORDS
    if subset == "custom":
        if not records_csv:
            raise ValueError("--records is required when --subset custom")
        return parse_records_csv(records_csv)
    raise ValueError(f"Unsupported subset: {subset}")


def write_split_files(
    train_records: List[str], test_records: List[str], split_dir: Path
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "train_records.txt").write_text("\n".join(train_records) + "\n", encoding="utf-8")
    (split_dir / "test_records.txt").write_text("\n".join(test_records) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MIT-BIH Arrhythmia records.")
    parser.add_argument(
        "--subset",
        choices=["sample", "all", "custom"],
        default="sample",
        help="Which record set to download.",
    )
    parser.add_argument(
        "--records",
        type=str,
        default=None,
        help="Comma-separated records for custom mode, e.g. 100,101,103.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/raw/mitdb",
        help="Destination directory for MIT-BIH files.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.3,
        help="Record-level test split ratio.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic split.",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default="data/splits",
        help="Where train/test record lists are saved.",
    )
    args = parser.parse_args()

    records = resolve_records(args.subset, args.records)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Downloading {len(records)} records to: {out_dir.resolve()}")
    wfdb.dl_database("mitdb", dl_dir=str(out_dir), records=records)

    train_recs, test_recs = make_record_split(records, test_ratio=args.test_ratio, seed=args.seed)
    write_split_files(train_recs, test_recs, Path(args.split_dir))

    print("[INFO] Done.")
    print(f"[INFO] Train records: {len(train_recs)}")
    print(f"[INFO] Test records : {len(test_recs)}")
    print(f"[INFO] Split files  : {Path(args.split_dir).resolve()}")


if __name__ == "__main__":
    main()
