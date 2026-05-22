"""Per-detector evaluation summary + wrong-case visualization for R-peak detection."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.detectors import DETECTORS
from src.evaluation.rpeak_eval import (
    classification_metrics,
    coverage_at_tolerances,
    load_record_split,
    load_signal_and_refs,
    localization_metrics,
    match_peaks_with_tolerance,
    nearest_error_per_ref,
)
from src.evaluation.visualize_detector_stages import (
    ViewWindow,
    configure_matplotlib_text,
    pick_window,
    visualize_elgendi,
    visualize_pan_tompkins,
)


@dataclass
class RecordResult:
    detector: str
    split: str
    record: str
    fs: float
    n_ref: int
    n_pred: int
    tp: int
    fp: int
    fn: int
    se: float
    ppv: float
    f1: float
    mae_ms: float
    rmse_ms: float
    bias_ms: float
    cov18: float
    cov54: float
    unmatched_refs: np.ndarray
    unmatched_preds: np.ndarray


def write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def to_float_or_nan(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def compute_record_result(
    detector_name: str,
    split_name: str,
    record: str,
    data_dir: str,
    tol_samples: int,
) -> RecordResult:
    fn = DETECTORS[detector_name]
    sig, fs, refs = load_signal_and_refs(os.path.join(data_dir, record))
    preds = fn(sig, fs).astype(int)
    preds = preds[(preds >= 0) & (preds < sig.size)]

    m = match_peaks_with_tolerance(refs, preds, tol_samples=tol_samples)
    cls = classification_metrics(m.tp, m.fp, m.fn)
    loc = localization_metrics(m.signed_errors, fs=fs)
    cov = coverage_at_tolerances(refs, preds, [18, 54])

    # refs/preds are sample indices and unique in this setting.
    unmatched_refs = refs[~np.isin(refs, m.matched_ref)]
    unmatched_preds = preds[~np.isin(preds, m.matched_pred)]

    return RecordResult(
        detector=detector_name,
        split=split_name,
        record=record,
        fs=fs,
        n_ref=int(refs.size),
        n_pred=int(preds.size),
        tp=int(m.tp),
        fp=int(m.fp),
        fn=int(m.fn),
        se=float(cls["se"]),
        ppv=float(cls["ppv"]),
        f1=float(cls["f1"]),
        mae_ms=to_float_or_nan(loc["mae_ms"]),
        rmse_ms=to_float_or_nan(loc["rmse_ms"]),
        bias_ms=to_float_or_nan(loc["bias_ms"]),
        cov18=to_float_or_nan(cov["cov@18"]),
        cov54=to_float_or_nan(cov["cov@54"]),
        unmatched_refs=unmatched_refs.astype(int),
        unmatched_preds=unmatched_preds.astype(int),
    )


def summarize_detector(results: list[RecordResult]) -> dict[str, Any]:
    tp = int(sum(r.tp for r in results))
    fp = int(sum(r.fp for r in results))
    fn = int(sum(r.fn for r in results))
    n_ref = int(sum(r.n_ref for r in results))
    n_pred = int(sum(r.n_pred for r in results))
    cls = classification_metrics(tp, fp, fn)

    # Aggregate localization from matched counts (weighted via concatenation surrogate)
    # We also keep nearest/cov from concatenated records for practical comparability.
    se = float(cls["se"])
    ppv = float(cls["ppv"])
    f1 = float(cls["f1"])

    return {
        "n_ref": n_ref,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "se": se,
        "ppv": ppv,
        "f1": f1,
    }


def save_error_compare_plot(
    out_path: str,
    title: str,
    sig: np.ndarray,
    fs: float,
    refs: np.ndarray,
    preds: np.ndarray,
    center_sample: int,
    window_sec: float,
) -> ViewWindow:
    import matplotlib.pyplot as plt

    vw = pick_window(
        refs=refs,
        n_samples=sig.size,
        fs=fs,
        beat_index=0,
        window_sec=window_sec,
        center_sample=center_sample,
    )
    t = np.arange(vw.right - vw.left, dtype=float) / fs
    sig_v = sig[vw.left : vw.right]
    refs_v = refs[(refs >= vw.left) & (refs < vw.right)]
    preds_v = preds[(preds >= vw.left) & (preds < vw.right)]

    fig, ax = plt.subplots(1, 1, figsize=(12, 3.8))
    ax.plot(t, sig_v, color="black", linewidth=1.0, label="Raw ECG")
    for r in refs_v:
        ax.axvline((r - vw.left) / fs, color="tab:green", alpha=0.35, linewidth=1.0)
    for p in preds_v:
        ax.axvline((p - vw.left) / fs, color="tab:red", alpha=0.35, linewidth=1.0)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ECG")
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return vw


def stage_visualize_error_case(
    detector_name: str,
    sig: np.ndarray,
    refs: np.ndarray,
    fs: float,
    vw: ViewWindow,
    out_path: str,
) -> None:
    # Keep stage-visualization support focused on the two algorithms the user asked for.
    if detector_name == "elgendi":
        visualize_elgendi(
            raw=sig,
            refs=refs,
            fs=fs,
            vw=vw,
            out_path=out_path,
            threshold_mode="offset_global",
            b=0.08,
            tloc_sec=5.0,
            show=False,
        )
        return

    if detector_name in {"pan_tompkins", "pan_tompkins_original"}:
        visualize_pan_tompkins(
            raw=sig,
            refs=refs,
            fs=fs,
            vw=vw,
            out_path=out_path,
            threshold_mode="dual_adaptive",
            k=3.0,
            gamma=3.0,
            tloc_sec=5.0,
            use_twave_discrimination=True,
            show=False,
        )
        return

    if detector_name == "pan_tompkins_pt":
        visualize_pan_tompkins(
            raw=sig,
            refs=refs,
            fs=fs,
            vw=vw,
            out_path=out_path,
            threshold_mode="global_mad",
            k=3.0,
            gamma=3.0,
            tloc_sec=5.0,
            use_twave_discrimination=False,
            show=False,
        )
        return

    if detector_name == "pan_tompkins_ptpp":
        visualize_pan_tompkins(
            raw=sig,
            refs=refs,
            fs=fs,
            vw=vw,
            out_path=out_path,
            threshold_mode="local_mad",
            k=3.0,
            gamma=3.0,
            tloc_sec=5.0,
            use_twave_discrimination=False,
            show=False,
        )
        return


def select_error_cases(
    detector_results: list[RecordResult],
    error_type: str,
    max_cases: int,
) -> list[tuple[str, int]]:
    """
    Pick representative wrong cases as (record, sample).
    error_type: 'fp' or 'fn'
    """
    out: list[tuple[str, int]] = []
    if max_cases <= 0:
        return out

    if error_type not in {"fp", "fn"}:
        return out

    key = (lambda r: r.fp) if error_type == "fp" else (lambda r: r.fn)
    sorted_records = sorted(detector_results, key=key, reverse=True)
    for rr in sorted_records:
        if len(out) >= max_cases:
            break
        arr = rr.unmatched_preds if error_type == "fp" else rr.unmatched_refs
        if arr.size == 0:
            continue
        out.append((rr.record, int(arr[0])))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate detectors and visualize wrong R-peak cases.")
    parser.add_argument("--data-dir", type=str, default="data/raw/mitdb")
    parser.add_argument("--split-dir", type=str, default="data/splits")
    parser.add_argument("--detectors", type=str, default="elgendi,pan_tompkins")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test", "both"])
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="0 means all records in selected split(s)",
    )
    parser.add_argument("--tol-ms", type=float, default=50.0)
    parser.add_argument("--window-sec", type=float, default=2.0)
    parser.add_argument("--max-error-viz-per-type", type=int, default=3)
    parser.add_argument("--output-summary-csv", type=str, default="results/rpeak_error_summary.csv")
    parser.add_argument("--output-record-csv", type=str, default="results/rpeak_error_per_record.csv")
    parser.add_argument("--error-viz-dir", type=str, default="results/rpeak_error_viz")
    parser.add_argument(
        "--no-stage-viz",
        action="store_true",
        help="save only lightweight compare plots for wrong cases",
    )
    args = parser.parse_args()

    configure_matplotlib_text()

    train_recs, test_recs = load_record_split(args.split_dir)
    if args.max_records > 0:
        train_recs = train_recs[: args.max_records]
        test_recs = test_recs[: args.max_records]
    split_records: list[tuple[str, list[str]]] = []
    if args.split in {"train", "both"}:
        split_records.append(("train", train_recs))
    if args.split in {"test", "both"}:
        split_records.append(("test", test_recs))

    det_names = [x.strip() for x in args.detectors.split(",") if x.strip()]
    for dn in det_names:
        if dn not in DETECTORS:
            raise KeyError(f"Unknown detector key: {dn}")

    # Determine tolerance samples using the first available record fs.
    fs0 = None
    for _, recs in split_records:
        if recs:
            _, fs0, _ = load_signal_and_refs(os.path.join(args.data_dir, recs[0]))
            break
    if fs0 is None:
        raise RuntimeError("No records found in selected split.")
    tol_samples = int(round(args.tol_ms * fs0 / 1000.0))

    summary_rows: list[dict[str, Any]] = []
    record_rows: list[dict[str, Any]] = []
    all_results: dict[tuple[str, str], list[RecordResult]] = {}

    print("=== R-peak Error Report ===")
    print(f"Detectors: {det_names}")
    print(f"Split: {args.split}")
    print(f"Tolerance: +/-{args.tol_ms:.1f}ms ({tol_samples} samples)")
    print()

    for split_name, recs in split_records:
        if not recs:
            continue
        for dn in det_names:
            results: list[RecordResult] = []
            for i, rec in enumerate(recs, start=1):
                rr = compute_record_result(
                    detector_name=dn,
                    split_name=split_name,
                    record=rec,
                    data_dir=args.data_dir,
                    tol_samples=tol_samples,
                )
                results.append(rr)
                record_rows.append(
                    {
                        "detector": rr.detector,
                        "split": rr.split,
                        "record": rr.record,
                        "tol_ms": args.tol_ms,
                        "n_ref": rr.n_ref,
                        "n_pred": rr.n_pred,
                        "tp": rr.tp,
                        "fp": rr.fp,
                        "fn": rr.fn,
                        "se": rr.se,
                        "ppv": rr.ppv,
                        "f1": rr.f1,
                        "mae_ms": rr.mae_ms,
                        "rmse_ms": rr.rmse_ms,
                        "bias_ms": rr.bias_ms,
                        "cov@18": rr.cov18,
                        "cov@54": rr.cov54,
                    }
                )
                print(
                    f"[{dn} {split_name}] {i}/{len(recs)} {rec} | "
                    f"tp={rr.tp} fp={rr.fp} fn={rr.fn} f1={rr.f1:.4f}"
                )

            agg = summarize_detector(results)
            summary_rows.append(
                {
                    "detector": dn,
                    "split": split_name,
                    "tol_ms": args.tol_ms,
                    **agg,
                }
            )
            all_results[(dn, split_name)] = results
            print(
                f"== {dn} ({split_name}) == "
                f"refs={agg['n_ref']} preds={agg['n_pred']} tp={agg['tp']} fp={agg['fp']} fn={agg['fn']} "
                f"se={agg['se']:.4f} ppv={agg['ppv']:.4f} f1={agg['f1']:.4f}"
            )
            print()

    write_csv(args.output_summary_csv, summary_rows)
    write_csv(args.output_record_csv, record_rows)
    print(f"Saved summary CSV: {args.output_summary_csv}")
    print(f"Saved per-record CSV: {args.output_record_csv}")

    # Wrong-case visualization
    for (dn, split_name), det_results in all_results.items():
        fp_cases = select_error_cases(
            detector_results=det_results,
            error_type="fp",
            max_cases=args.max_error_viz_per_type,
        )
        fn_cases = select_error_cases(
            detector_results=det_results,
            error_type="fn",
            max_cases=args.max_error_viz_per_type,
        )
        for err_type, cases in (("fp", fp_cases), ("fn", fn_cases)):
            for rank, (record, sample) in enumerate(cases, start=1):
                sig, fs, refs = load_signal_and_refs(os.path.join(args.data_dir, record))
                preds = DETECTORS[dn](sig, fs).astype(int)
                preds = preds[(preds >= 0) & (preds < sig.size)]

                subdir = os.path.join(args.error_viz_dir, split_name, dn, err_type)
                fname = f"{record}_{err_type}_{rank:02d}_sample{sample}"
                compare_path = os.path.join(subdir, f"{fname}_compare.png")
                title = (
                    f"{dn} {split_name} {record} | {err_type.upper()} case #{rank} "
                    f"(sample={sample}) | green=label, red=pred"
                )
                vw = save_error_compare_plot(
                    out_path=compare_path,
                    title=title,
                    sig=sig,
                    fs=fs,
                    refs=refs,
                    preds=preds,
                    center_sample=sample,
                    window_sec=args.window_sec,
                )
                if not args.no_stage_viz:
                    stage_path = os.path.join(subdir, f"{fname}_stage.png")
                    try:
                        stage_visualize_error_case(
                            detector_name=dn,
                            sig=sig,
                            refs=refs,
                            fs=fs,
                            vw=vw,
                            out_path=stage_path,
                        )
                    except Exception:
                        # Keep report robust even if stage plot is unsupported for a detector.
                        pass

    print(f"Saved wrong-case visualizations under: {args.error_viz_dir}")


if __name__ == "__main__":
    main()
