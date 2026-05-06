"""R-peak 검출기 평가 유틸과 실행 스크립트."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np
import wfdb

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.detectors import DETECTORS


# MIT-BIH에서 비트(beat)로 취급할 주요 어노테이션 심볼
BEAT_SYMBOLS = {
    "N",
    "L",
    "R",
    "A",
    "a",
    "J",
    "S",
    "V",
    "F",
    "e",
    "j",
    "E",
    "/",
    "f",
    "Q",
}


@dataclass
class MatchResult:
    """참조 피크와 검출 피크 매칭 결과."""

    tp: int
    fp: int
    fn: int
    matched_ref: np.ndarray
    matched_pred: np.ndarray
    signed_errors: np.ndarray


def read_split_file(path: str) -> list[str]:
    """줄 단위 레코드 ID 파일을 읽는다."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines()]
    return [x for x in lines if x]


def load_record_split(split_dir: str) -> tuple[list[str], list[str]]:
    """train/test 레코드 분할 파일을 읽는다."""
    train_path = os.path.join(split_dir, "train_records.txt")
    test_path = os.path.join(split_dir, "test_records.txt")
    return read_split_file(train_path), read_split_file(test_path)


def load_signal_and_refs(record_path: str) -> tuple[np.ndarray, float, np.ndarray]:
    """레코드에서 신호와 참조 R-peak(beat annotation) 샘플 인덱스를 읽는다."""
    rec = wfdb.rdrecord(record_path)
    ann = wfdb.rdann(record_path, "atr")

    sig = rec.p_signal[:, 0].astype(float)
    fs = float(rec.fs)

    idx = np.asarray(ann.sample, dtype=int)
    sym = np.asarray(ann.symbol)
    mask = np.isin(sym, list(BEAT_SYMBOLS))
    refs = idx[mask]
    return sig, fs, refs


def match_peaks_with_tolerance(
    refs: np.ndarray,
    preds: np.ndarray,
    tol_samples: int,
) -> MatchResult:
    """
    허용오차 기반 1:1 매칭.

    정렬된 refs/preds를 시간축으로 순회하면서 가장 자연스러운 beat-by-beat 매칭을 만든다.
    """
    r = np.sort(refs.astype(int))
    p = np.sort(preds.astype(int))
    tol = int(max(0, tol_samples))

    i = 0
    j = 0
    mr: list[int] = []
    mp: list[int] = []

    while i < r.size and j < p.size:
        d = p[j] - r[i]
        if abs(d) <= tol:
            mr.append(i)
            mp.append(j)
            i += 1
            j += 1
        elif p[j] < (r[i] - tol):
            j += 1
        else:
            i += 1

    matched_ref = r[np.asarray(mr, dtype=int)] if mr else np.zeros(0, dtype=int)
    matched_pred = p[np.asarray(mp, dtype=int)] if mp else np.zeros(0, dtype=int)
    errors = (matched_pred - matched_ref).astype(float)

    tp = int(matched_ref.size)
    fp = int(p.size - tp)
    fn = int(r.size - tp)
    return MatchResult(
        tp=tp,
        fp=fp,
        fn=fn,
        matched_ref=matched_ref,
        matched_pred=matched_pred,
        signed_errors=errors,
    )


def classification_metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    """TP/FP/FN에서 Se/PPV/F1을 계산한다."""
    se = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * se * ppv) / (se + ppv) if (se + ppv) > 0 else 0.0
    return {"se": se, "ppv": ppv, "f1": f1}


def localization_metrics(errors: np.ndarray, fs: float) -> dict[str, float]:
    """매칭된 피크 오차(샘플 단위)에서 위치 오차 지표를 계산한다."""
    if errors.size == 0:
        return {
            "mae_samples": float("nan"),
            "rmse_samples": float("nan"),
            "bias_samples": float("nan"),
            "mae_ms": float("nan"),
            "rmse_ms": float("nan"),
            "bias_ms": float("nan"),
        }

    mae_s = float(np.mean(np.abs(errors)))
    rmse_s = float(np.sqrt(np.mean(errors**2)))
    bias_s = float(np.mean(errors))
    scale = 1000.0 / fs

    return {
        "mae_samples": mae_s,
        "rmse_samples": rmse_s,
        "bias_samples": bias_s,
        "mae_ms": mae_s * scale,
        "rmse_ms": rmse_s * scale,
        "bias_ms": bias_s * scale,
    }


def nearest_error_per_ref(refs: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """
    각 참조 피크에서 '가장 가까운 검출 피크'와의 절대 거리(샘플)를 계산한다.

    주의: 이 지표는 1:1 매칭 제약을 강제하지 않는다.
    """
    r = np.sort(refs.astype(int))
    p = np.sort(preds.astype(int))
    if r.size == 0 or p.size == 0:
        return np.zeros(0, dtype=float)

    out = np.zeros(r.size, dtype=float)
    j = 0
    for i, rv in enumerate(r):
        while j + 1 < p.size and abs(p[j + 1] - rv) <= abs(p[j] - rv):
            j += 1
        out[i] = abs(p[j] - rv)
    return out


def coverage_at_tolerances(
    refs: np.ndarray,
    preds: np.ndarray,
    tolerances_samples: list[int],
) -> dict[str, float]:
    """nearest 기준으로 허용오차별 커버리지(%)를 계산한다."""
    near = nearest_error_per_ref(refs, preds)
    if near.size == 0:
        return {f"cov@{t}": float("nan") for t in tolerances_samples}
    return {f"cov@{t}": float(np.mean(near <= t)) for t in tolerances_samples}


def evaluate_detector_on_records(
    detector_fn: Callable[[np.ndarray, float], np.ndarray],
    records: list[str],
    data_dir: str,
    tol_samples: int,
    pred_shift_samples: int = 0,
    coverage_tols: list[int] | None = None,
    progress_prefix: str | None = None,
) -> dict[str, float]:
    """레코드 목록 전체에 대해 검출기를 평가한다."""
    all_tp = 0
    all_fp = 0
    all_fn = 0
    all_errors: list[np.ndarray] = []
    all_near: list[np.ndarray] = []
    fs_last = 360.0

    if coverage_tols is None:
        coverage_tols = [5, 10, 18, 30, 54]  # 5, 10, 50ms, 83ms, 150ms@360Hz

    refs_all: list[np.ndarray] = []
    preds_all: list[np.ndarray] = []

    for idx, r in enumerate(records, start=1):
        if progress_prefix:
            print(f"[{progress_prefix}] {idx}/{len(records)} : record {r}")
        path = os.path.join(data_dir, r)
        sig, fs, refs = load_signal_and_refs(path)
        fs_last = fs

        preds = detector_fn(sig, fs).astype(int)
        if pred_shift_samples != 0:
            preds = preds - int(pred_shift_samples)
        preds = preds[(preds >= 0) & (preds < sig.size)]

        m = match_peaks_with_tolerance(refs, preds, tol_samples=tol_samples)
        all_tp += m.tp
        all_fp += m.fp
        all_fn += m.fn
        all_errors.append(m.signed_errors)

        near = nearest_error_per_ref(refs, preds)
        if near.size > 0:
            all_near.append(near)

        refs_all.append(refs)
        preds_all.append(preds)

    cls = classification_metrics(all_tp, all_fp, all_fn)
    err = (
        np.concatenate(all_errors)
        if any(x.size > 0 for x in all_errors)
        else np.zeros(0, dtype=float)
    )
    loc = localization_metrics(err, fs=fs_last)

    if refs_all and preds_all:
        refs_cat = np.concatenate(refs_all) if refs_all else np.zeros(0, dtype=int)
        preds_cat = np.concatenate(preds_all) if preds_all else np.zeros(0, dtype=int)
        cov = coverage_at_tolerances(refs_cat, preds_cat, coverage_tols)
    else:
        cov = {f"cov@{t}": float("nan") for t in coverage_tols}

    near_cat = np.concatenate(all_near) if all_near else np.zeros(0, dtype=float)
    near_mae = float(np.mean(near_cat)) if near_cat.size > 0 else float("nan")
    near_rmse = float(np.sqrt(np.mean(near_cat**2))) if near_cat.size > 0 else float("nan")

    out = {
        "tp": float(all_tp),
        "fp": float(all_fp),
        "fn": float(all_fn),
        **cls,
        **loc,
        "nearest_mae_samples": near_mae,
        "nearest_rmse_samples": near_rmse,
        "nearest_mae_ms": near_mae * (1000.0 / fs_last) if np.isfinite(near_mae) else float("nan"),
        "nearest_rmse_ms": near_rmse * (1000.0 / fs_last) if np.isfinite(near_rmse) else float("nan"),
    }
    out.update(cov)
    return out


def estimate_shift_from_train(
    detector_fn: Callable[[np.ndarray, float], np.ndarray],
    records: list[str],
    data_dir: str,
    shift_match_tol_samples: int,
) -> int:
    """
    train 데이터에서 검출-참조 signed error 중앙값으로 오프셋을 추정한다.

    반환값을 test에서 `pred - shift`로 적용하면 위치 바이어스를 줄일 수 있다.
    """
    all_err: list[np.ndarray] = []
    for r in records:
        path = os.path.join(data_dir, r)
        sig, fs, refs = load_signal_and_refs(path)
        preds = detector_fn(sig, fs).astype(int)
        m = match_peaks_with_tolerance(refs, preds, tol_samples=shift_match_tol_samples)
        if m.signed_errors.size > 0:
            all_err.append(m.signed_errors)
    if not all_err:
        return 0
    err = np.concatenate(all_err)
    shift = int(np.round(np.median(err)))
    return shift


def format_metrics_line(name: str, m: dict[str, float]) -> str:
    """요약 출력 문자열."""
    return (
        f"{name:24s} | Se {m['se']:.4f} | PPV {m['ppv']:.4f} | F1 {m['f1']:.4f} | "
        f"MAE {m['mae_ms']:.2f}ms | RMSE {m['rmse_ms']:.2f}ms | "
        f"NearMAE {m['nearest_mae_ms']:.2f}ms | cov@18 {m['cov@18']:.4f} | cov@54 {m['cov@54']:.4f}"
    )


def metrics_to_row(detector: str, split: str, tol_ms: float, shift: int, m: dict[str, float]) -> dict[str, float | str]:
    """CSV 저장용 row dict를 만든다."""
    row: dict[str, float | str] = {
        "detector": detector,
        "split": split,
        "tol_ms": tol_ms,
        "shift_samples": shift,
    }
    row.update(m)
    return row


def write_csv(path: str, rows: list[dict[str, float | str]]) -> None:
    """결과 dict 목록을 CSV로 저장한다."""
    import csv

    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="R-peak detector evaluation")
    parser.add_argument("--data-dir", type=str, default="data/raw/mitdb")
    parser.add_argument("--split-dir", type=str, default="data/splits")
    parser.add_argument(
        "--detectors",
        type=str,
        default="pan_tompkins_original,elgendi,kf_proposed",
        help="comma-separated detector keys from src.detectors.DETECTORS",
    )
    parser.add_argument(
        "--tol-ms",
        type=float,
        default=50.0,
        help="TP 판정 허용오차(ms). 기본 50ms",
    )
    parser.add_argument(
        "--shift-calibration",
        action="store_true",
        help="train에서 예측 오프셋(중앙값)을 추정해 test에 보정 적용",
    )
    parser.add_argument(
        "--max-train-records",
        type=int,
        default=0,
        help="train 레코드 최대 개수(0이면 전체)",
    )
    parser.add_argument(
        "--max-test-records",
        type=int,
        default=0,
        help="test 레코드 최대 개수(0이면 전체)",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="",
        help="결과 CSV 저장 경로(예: results/rpeak_eval.csv)",
    )
    args = parser.parse_args()

    train_recs, test_recs = load_record_split(args.split_dir)
    if args.max_train_records > 0:
        train_recs = train_recs[: args.max_train_records]
    if args.max_test_records > 0:
        test_recs = test_recs[: args.max_test_records]

    det_names = [x.strip() for x in args.detectors.split(",") if x.strip()]

    print("=== Split ===")
    print(f"Train records: {len(train_recs)}")
    print(f"Test  records: {len(test_recs)}")
    print()

    rows_for_csv: list[dict[str, float | str]] = []

    for dn in det_names:
        if dn not in DETECTORS:
            raise KeyError(f"Unknown detector key: {dn}")

    for dn in det_names:
        fn = DETECTORS[dn]

        # train 기준 sampling frequency를 읽어 tolerance 샘플로 변환
        # (MIT-BIH에서는 보통 360Hz로 동일)
        _, fs0, _ = load_signal_and_refs(os.path.join(args.data_dir, train_recs[0]))
        tol_samples = int(round(args.tol_ms * fs0 / 1000.0))
        shift_tol_samples = int(round(80.0 * fs0 / 1000.0))

        shift = 0
        if args.shift_calibration:
            shift = estimate_shift_from_train(
                detector_fn=fn,
                records=train_recs,
                data_dir=args.data_dir,
                shift_match_tol_samples=shift_tol_samples,
            )

        train_m = evaluate_detector_on_records(
            detector_fn=fn,
            records=train_recs,
            data_dir=args.data_dir,
            tol_samples=tol_samples,
            pred_shift_samples=0,
            progress_prefix=f"{dn} TRAIN",
        )
        test_m = evaluate_detector_on_records(
            detector_fn=fn,
            records=test_recs,
            data_dir=args.data_dir,
            tol_samples=tol_samples,
            pred_shift_samples=shift,
            progress_prefix=f"{dn} TEST",
        )

        print(f"=== {dn} ===")
        print(f"Tolerance: ±{args.tol_ms:.1f} ms ({tol_samples} samples)")
        print(f"Train-calibrated shift (samples): {shift}")
        print("TRAIN:", format_metrics_line(dn, train_m))
        print("TEST :", format_metrics_line(dn, test_m))
        print()

        rows_for_csv.append(metrics_to_row(dn, "train", args.tol_ms, 0, train_m))
        rows_for_csv.append(metrics_to_row(dn, "test", args.tol_ms, shift, test_m))

    if args.output_csv:
        out_dir = os.path.dirname(args.output_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        write_csv(args.output_csv, rows_for_csv)
        print(f"Saved CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
