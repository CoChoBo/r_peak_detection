# R-Peak Detection Project Skeleton

This project is split into:

1. Data download and storage
2. Detector implementation (3 methods)
3. Unified evaluation

## Folder layout

```text
rpeak/
  configs/
    records.py
  scripts/
    download_mitdb.py
  src/
    detectors/
      README.md
    evaluation/
      README.md
  data/
    raw/
      mitdb/          # MIT-BIH files (.dat, .hea, .atr)
    processed/        # preprocessed signals, optional
    splits/           # train/test record lists
  results/
```

## 1) Install

```bash
pip install wfdb
```

## 2) Download only (sample records)

```bash
python scripts/download_mitdb.py --subset sample
```

## 3) Download full MIT-BIH (48 records)

```bash
python scripts/download_mitdb.py --subset all
```

## 4) Optional custom record list

```bash
python scripts/download_mitdb.py --subset custom --records 100,101,103,105
```

The script also writes a deterministic record-level split:

- `data/splits/train_records.txt`
- `data/splits/test_records.txt`

Use those same split files for all 3 detectors to compare fairly.
