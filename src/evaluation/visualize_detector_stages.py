"""Stage-wise visualization for Elgendi and Pan-Tompkins detectors."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.detectors.elgendi import detect_rpeaks_with_debug as detect_elgendi_with_debug
from src.detectors.pan_tompkins import detect_rpeaks_with_debug as detect_pan_with_debug
from src.evaluation.rpeak_eval import load_signal_and_refs


@dataclass
class ViewWindow:
    left: int
    right: int
    center: int
    beat_index: int
    fs: float

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.right - self.left, dtype=float) / self.fs

    @property
    def center_t(self) -> float:
        return (self.center - self.left) / self.fs


def resolve_record_path(data_dir: str, record: str) -> str:
    record = record.strip()
    for ext in (".dat", ".hea", ".atr"):
        if record.endswith(ext):
            record = record[: -len(ext)]
            break
    if os.path.isabs(record):
        return record
    return os.path.join(data_dir, record)


def pick_window(
    refs: np.ndarray,
    n_samples: int,
    fs: float,
    beat_index: int,
    window_sec: float,
    center_sample: int,
) -> ViewWindow:
    if center_sample >= 0:
        center = int(np.clip(center_sample, 0, max(0, n_samples - 1)))
        used_beat = -1
    else:
        if refs.size == 0:
            center = n_samples // 2
            used_beat = -1
        else:
            if beat_index < 0:
                beat_index = 0
            if beat_index >= refs.size:
                raise ValueError(f"beat_index={beat_index} out of range. max={refs.size - 1}")
            center = int(refs[beat_index])
            used_beat = int(beat_index)

    half = max(1, int(round(0.5 * window_sec * fs)))
    left = max(0, center - half)
    right = min(n_samples, center + half + 1)
    return ViewWindow(left=left, right=right, center=center, beat_index=used_beat, fs=fs)


def crop_signal(sig: np.ndarray, vw: ViewWindow) -> np.ndarray:
    return np.asarray(sig[vw.left : vw.right], dtype=float)


def crop_indices(idxs: np.ndarray, vw: ViewWindow) -> np.ndarray:
    idxs = np.asarray(idxs, dtype=int)
    return idxs[(idxs >= vw.left) & (idxs < vw.right)]


def _draw_lines(ax, refs: np.ndarray, preds: np.ndarray, cands: np.ndarray, vw: ViewWindow) -> None:
    for r in refs:
        ax.axvline((r - vw.left) / vw.fs, color="tab:green", alpha=0.25, linewidth=1.0)
    for p in preds:
        ax.axvline((p - vw.left) / vw.fs, color="tab:red", alpha=0.35, linewidth=1.0)
    if cands.size > 0:
        for c in cands:
            ax.axvline((c - vw.left) / vw.fs, color="tab:orange", alpha=0.20, linewidth=0.8)


def _plot_stage(
    ax,
    vw: ViewWindow,
    cur: np.ndarray,
    cur_label: str,
    refs: np.ndarray,
    preds: np.ndarray,
    cands: np.ndarray | None = None,
    prev: np.ndarray | None = None,
    prev_label: str | None = None,
    thr: np.ndarray | None = None,
    thr_label: str | None = None,
    title: str = "",
) -> None:
    t = vw.t
    ax.plot(t, cur, color="tab:blue", linewidth=1.1, label=cur_label)
    if prev is not None and prev_label:
        ax.plot(t, prev, color="tab:gray", linewidth=0.9, alpha=0.7, label=prev_label)
    if thr is not None and thr_label:
        ax.plot(t, thr, color="tab:purple", linewidth=1.0, alpha=0.9, label=thr_label)

    refs_v = crop_indices(refs, vw)
    preds_v = crop_indices(preds, vw)
    cand_v = crop_indices(np.asarray(cands, dtype=int), vw) if cands is not None else np.zeros(0, dtype=int)
    _draw_lines(ax, refs_v, preds_v, cand_v, vw)

    ax.axvline(vw.center_t, color="black", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend(loc="upper right", fontsize=8)


def _make_legend_text(vw: ViewWindow) -> str:
    if vw.beat_index >= 0:
        return f"Center beat index={vw.beat_index}, sample={vw.center}"
    return f"Center sample={vw.center}"


def visualize_elgendi(
    raw: np.ndarray,
    refs: np.ndarray,
    fs: float,
    vw: ViewWindow,
    out_path: str,
    threshold_mode: str,
    b: float,
    tloc_sec: float,
    show: bool,
) -> None:
    import matplotlib.pyplot as plt

    peaks, dbg = detect_elgendi_with_debug(
        raw,
        fs,
        threshold_mode=threshold_mode,
        b=b,
        tloc_sec=tloc_sec,
    )
    pred = np.asarray(peaks, dtype=int)

    fig, axes = plt.subplots(5, 1, figsize=(14, 14), sharex=True)
    fig.suptitle(
        f"Elgendi stages | mode={threshold_mode}, b={b}, tloc_sec={tloc_sec}\n{_make_legend_text(vw)}",
        fontsize=12,
    )

    _plot_stage(
        axes[0],
        vw,
        crop_signal(raw, vw),
        "Raw ECG",
        refs=refs,
        preds=pred,
        title="Stage 0 - Raw signal + GT + detected peaks",
    )
    _plot_stage(
        axes[1],
        vw,
        crop_signal(dbg["bandpass"], vw),
        "Bandpass 8-20Hz",
        refs=refs,
        preds=pred,
        prev=crop_signal(raw, vw),
        prev_label="Raw ECG",
        title="Stage 1 - Bandpass (current) + Raw (previous)",
    )
    _plot_stage(
        axes[2],
        vw,
        crop_signal(dbg["squared"], vw),
        "Squared energy",
        refs=refs,
        preds=pred,
        prev=crop_signal(dbg["bandpass"], vw),
        prev_label="Bandpass",
        title="Stage 2 - Squared (current) + Bandpass (previous)",
    )
    _plot_stage(
        axes[3],
        vw,
        crop_signal(dbg["ma_qrs"], vw),
        "MA_QRS (97ms)",
        refs=refs,
        preds=pred,
        prev=crop_signal(dbg["ma_beat"], vw),
        prev_label="MA_Beat (611ms)",
        thr=crop_signal(dbg["threshold"], vw),
        thr_label="Threshold",
        title="Stage 3 - MA signals + threshold",
    )
    _plot_stage(
        axes[4],
        vw,
        crop_signal(dbg["bandpass"], vw),
        "Bandpass for localization",
        refs=refs,
        preds=pred,
        cands=np.asarray(dbg.get("raw_candidates", np.zeros(0, dtype=int)), dtype=int),
        prev=crop_signal(dbg["ma_qrs"], vw),
        prev_label="MA_QRS",
        title="Stage 4 - Candidate blocks/peaks + final peaks",
    )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def visualize_pan_tompkins(
    raw: np.ndarray,
    refs: np.ndarray,
    fs: float,
    vw: ViewWindow,
    out_path: str,
    threshold_mode: str,
    k: float,
    gamma: float,
    tloc_sec: float,
    use_twave_discrimination: bool,
    show: bool,
) -> None:
    import matplotlib.pyplot as plt

    peaks, dbg = detect_pan_with_debug(
        raw,
        fs,
        threshold_mode=threshold_mode,
        k=k,
        gamma=gamma,
        tloc_sec=tloc_sec,
        use_twave_discrimination=use_twave_discrimination,
    )
    pred = np.asarray(peaks, dtype=int)
    cand = np.asarray(dbg.get("cand_peaks", np.zeros(0, dtype=int)), dtype=int)

    fig, axes = plt.subplots(5, 1, figsize=(14, 14), sharex=True)
    fig.suptitle(
        "Pan-Tompkins stages | "
        f"mode={threshold_mode}, k={k}, gamma={gamma}, tloc_sec={tloc_sec}, twave={use_twave_discrimination}\n"
        f"{_make_legend_text(vw)}",
        fontsize=12,
    )

    _plot_stage(
        axes[0],
        vw,
        crop_signal(raw, vw),
        "Raw ECG",
        refs=refs,
        preds=pred,
        cands=cand,
        title="Stage 0 - Raw signal + GT + detected peaks",
    )
    _plot_stage(
        axes[1],
        vw,
        crop_signal(dbg["bandpass"], vw),
        "Bandpass 5-15Hz",
        refs=refs,
        preds=pred,
        cands=cand,
        prev=crop_signal(raw, vw),
        prev_label="Raw ECG",
        title="Stage 1 - Bandpass (current) + Raw (previous)",
    )
    _plot_stage(
        axes[2],
        vw,
        crop_signal(dbg["derivative"], vw),
        "Derivative (5-point)",
        refs=refs,
        preds=pred,
        cands=cand,
        prev=crop_signal(dbg["bandpass"], vw),
        prev_label="Bandpass",
        title="Stage 2 - Derivative (current) + Bandpass (previous)",
    )
    _plot_stage(
        axes[3],
        vw,
        crop_signal(dbg["squared"], vw),
        "Squared derivative",
        refs=refs,
        preds=pred,
        cands=cand,
        prev=crop_signal(dbg["derivative"], vw),
        prev_label="Derivative",
        title="Stage 3 - Squared (current) + Derivative (previous)",
    )

    threshold = dbg.get("threshold")
    if threshold is None and threshold_mode == "dual_adaptive":
        threshold = np.nan_to_num(np.asarray(dbg.get("th_i1_trace", np.nan), dtype=float), nan=np.nan)

    _plot_stage(
        axes[4],
        vw,
        crop_signal(dbg["mwi"], vw),
        "MWI (150ms)",
        refs=refs,
        preds=pred,
        cands=cand,
        prev=crop_signal(dbg["squared"], vw),
        prev_label="Squared",
        thr=crop_signal(threshold, vw) if threshold is not None else None,
        thr_label="Threshold",
        title="Stage 4 - MWI + threshold + candidate/final peaks",
    )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize detector stages for one MIT-BIH record/beat.")
    parser.add_argument("--data-dir", type=str, default="data/raw/mitdb")
    parser.add_argument("--record", type=str, required=True, help="Record id, e.g. 100")
    parser.add_argument("--beat-index", type=int, default=0, help="Reference beat index to center the window on")
    parser.add_argument("--center-sample", type=int, default=-1, help="Manual center sample. Overrides beat-index")
    parser.add_argument("--window-sec", type=float, default=2.4, help="Visualization window length in seconds")
    parser.add_argument("--out-dir", type=str, default="results/stage_viz")
    parser.add_argument("--show", action="store_true")

    parser.add_argument(
        "--detectors",
        type=str,
        default="elgendi,pan_tompkins",
        help="Comma-separated: elgendi,pan_tompkins",
    )

    parser.add_argument(
        "--elgendi-mode",
        type=str,
        default="offset_global",
        choices=["offset_global", "offset_local", "mad_local"],
    )
    parser.add_argument("--elgendi-b", type=float, default=0.08)
    parser.add_argument("--elgendi-tloc-sec", type=float, default=5.0)

    parser.add_argument(
        "--pan-mode",
        type=str,
        default="dual_adaptive",
        choices=["dual_adaptive", "global_mad", "local_mad"],
    )
    parser.add_argument("--pan-k", type=float, default=3.0)
    parser.add_argument("--pan-gamma", type=float, default=3.0)
    parser.add_argument("--pan-tloc-sec", type=float, default=5.0)
    parser.add_argument("--pan-no-twave", action="store_true")
    args = parser.parse_args()

    record_path = resolve_record_path(args.data_dir, args.record)
    raw, fs, refs = load_signal_and_refs(record_path)
    vw = pick_window(
        refs=refs,
        n_samples=raw.size,
        fs=fs,
        beat_index=args.beat_index,
        window_sec=args.window_sec,
        center_sample=args.center_sample,
    )

    detectors = [x.strip() for x in args.detectors.split(",") if x.strip()]
    out_base = f"record_{os.path.basename(record_path)}_center_{vw.center}"

    if "elgendi" in detectors:
        out_path = os.path.join(args.out_dir, f"{out_base}_elgendi.png")
        visualize_elgendi(
            raw=raw,
            refs=refs,
            fs=fs,
            vw=vw,
            out_path=out_path,
            threshold_mode=args.elgendi_mode,
            b=args.elgendi_b,
            tloc_sec=args.elgendi_tloc_sec,
            show=args.show,
        )
        print(f"Saved Elgendi figure: {out_path}")

    if "pan_tompkins" in detectors:
        out_path = os.path.join(args.out_dir, f"{out_base}_pan_tompkins.png")
        visualize_pan_tompkins(
            raw=raw,
            refs=refs,
            fs=fs,
            vw=vw,
            out_path=out_path,
            threshold_mode=args.pan_mode,
            k=args.pan_k,
            gamma=args.pan_gamma,
            tloc_sec=args.pan_tloc_sec,
            use_twave_discrimination=not args.pan_no_twave,
            show=args.show,
        )
        print(f"Saved Pan-Tompkins figure: {out_path}")


if __name__ == "__main__":
    main()
