"""Stage-wise visualization for Elgendi/Pan-Tompkins and R-peak comparison (optional KF)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.detectors.elgendi import detect_rpeaks_with_debug as detect_elgendi_with_debug
from src.detectors.kf_proposed import detect_rpeaks_with_debug as detect_kf_with_debug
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


def configure_matplotlib_text() -> None:
    """
    Configure matplotlib text rendering to reduce mojibake/font issues on Windows.
    """
    import matplotlib as mpl

    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = [
        "Malgun Gothic",
        "NanumGothic",
        "AppleGothic",
        "DejaVu Sans",
    ]
    mpl.rcParams["axes.unicode_minus"] = False


def resolve_record_path(data_dir: str, record: str) -> str:
    record = record.strip()
    for ext in (".dat", ".hea", ".atr"):
        if record.endswith(ext):
            record = record[: -len(ext)]
            break
    if os.path.isabs(record):
        return record
    return os.path.join(data_dir, record)


KF_PARAM_KEYS = [
    "threshold_mode",
    "gamma",
    "ws_ms",
    "tloc_sec",
    "min_width_ms",
    "min_distance_ms",
    "use_rr_adaptive_refractory",
    "rr_refractory_ratio",
    "rr_history_len",
    "use_twave_suppression",
    "twave_rr_low_ms",
    "twave_rr_high_ms",
    "twave_slope_ratio",
    "threshold_floor_quantile",
    "threshold_floor_ratio",
    "f_q",
    "zeta_q",
    "f_t",
    "zeta_t",
    "cq",
    "ct",
    "q_b",
    "q_bdot",
    "q_q1",
    "q_q2",
    "q_t1",
    "q_t2",
    "r_meas",
]


def load_kf_params_from_json(path: str) -> dict[str, Any]:
    if not path:
        return {}
    if not os.path.exists(path):
        raise FileNotFoundError(f"kf best json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {k: data[k] for k in KF_PARAM_KEYS if k in data}


def pick_window(
    refs: np.ndarray,
    n_samples: int,
    fs: float,
    beat_index: int,
    window_sec: float,
    center_sample: int,
    beats_in_window: int = 3,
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

    # If center_sample is manually provided, keep second-based cropping behavior.
    if center_sample >= 0 or refs.size == 0 or beats_in_window <= 0:
        half = max(1, int(round(0.5 * window_sec * fs)))
        left = max(0, center - half)
        right = min(n_samples, center + half + 1)
        return ViewWindow(left=left, right=right, center=center, beat_index=used_beat, fs=fs)

    # Beat-based windowing: show a fixed number of beats (default=3) around beat_index.
    n_beats = int(max(1, beats_in_window))
    half_beats = n_beats // 2
    start_idx = max(0, used_beat - half_beats)
    end_idx = min(refs.size - 1, start_idx + n_beats - 1)
    start_idx = max(0, end_idx - (n_beats - 1))

    if start_idx == end_idx:
        half = max(1, int(round(0.5 * window_sec * fs)))
        left = max(0, center - half)
        right = min(n_samples, center + half + 1)
        return ViewWindow(left=left, right=right, center=center, beat_index=used_beat, fs=fs)

    if start_idx > 0:
        left = int(round(0.5 * (int(refs[start_idx - 1]) + int(refs[start_idx]))))
    else:
        rr_f = max(1, int(refs[start_idx + 1]) - int(refs[start_idx]))
        left = int(round(int(refs[start_idx]) - 0.5 * rr_f))

    if end_idx < refs.size - 1:
        right = int(round(0.5 * (int(refs[end_idx]) + int(refs[end_idx + 1])))) + 1
    else:
        rr_b = max(1, int(refs[end_idx]) - int(refs[end_idx - 1]))
        right = int(round(int(refs[end_idx]) + 0.5 * rr_b)) + 1

    left = max(0, left)
    right = min(n_samples, max(left + 2, right))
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
    prev_on_secondary: bool = True,
) -> None:
    t = vw.t
    ax.plot(t, cur, color="tab:blue", linewidth=1.1, label=cur_label)
    legend_lines = []
    legend_labels = []
    cur_line = ax.lines[-1]
    legend_lines.append(cur_line)
    legend_labels.append(cur_label)

    if prev is not None and prev_label:
        # Keep previous-stage signal on a secondary y-axis so small-magnitude stages
        # (e.g., squared energy) remain visually interpretable.
        if prev_on_secondary:
            ax_prev = ax.twinx()
            prev_line = ax_prev.plot(
                t,
                prev,
                color="tab:gray",
                linewidth=0.9,
                alpha=0.7,
                linestyle="--",
                label=prev_label,
            )[0]
            # Hide secondary ticks/labels to avoid crowding across stacked subplots.
            ax_prev.set_yticks([])
            ax_prev.set_ylabel("")
            ax_prev.grid(False)
        else:
            prev_line = ax.plot(
                t,
                prev,
                color="tab:gray",
                linewidth=0.9,
                alpha=0.7,
                linestyle="--",
                label=prev_label,
            )[0]
        legend_lines.append(prev_line)
        legend_labels.append(prev_label)

    if thr is not None and thr_label:
        thr_arr = np.asarray(thr, dtype=float)
        finite = np.isfinite(thr_arr)
        finite_idx = np.flatnonzero(finite)
        sparse_threshold = False
        if finite_idx.size > 0:
            # Dual-adaptive Pan-Tompkins stores threshold only at candidate samples.
            # If almost all finite samples are isolated points, use markers instead of a line.
            if finite_idx.size == 1:
                max_run = 1
            else:
                cuts = np.where(np.diff(finite_idx) != 1)[0]
                run_starts = np.r_[0, cuts + 1]
                run_ends = np.r_[cuts, finite_idx.size - 1]
                max_run = int(np.max(run_ends - run_starts + 1))
            sparse_threshold = (finite_idx.size < max(12, int(0.10 * thr_arr.size))) and (max_run <= 1)

        if sparse_threshold and finite_idx.size > 0:
            thr_line = ax.plot(
                t[finite],
                thr_arr[finite],
                color="tab:purple",
                linestyle="none",
                marker="o",
                markersize=3.2,
                alpha=0.95,
                label=f"{thr_label} samples",
            )[0]
            legend_lines.append(thr_line)
            legend_labels.append(f"{thr_label} samples")
        else:
            thr_line = ax.plot(t, thr_arr, color="tab:purple", linewidth=1.0, alpha=0.9, label=thr_label)[0]
            legend_lines.append(thr_line)
            legend_labels.append(thr_label)

    refs_v = crop_indices(refs, vw)
    preds_v = crop_indices(preds, vw)
    cand_v = crop_indices(np.asarray(cands, dtype=int), vw) if cands is not None else np.zeros(0, dtype=int)
    _draw_lines(ax, refs_v, preds_v, cand_v, vw)

    ax.set_title(title)
    ax.set_ylabel(cur_label)
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend(legend_lines, legend_labels, loc="upper right", fontsize=8)


def _make_legend_text(vw: ViewWindow) -> str:
    if vw.beat_index >= 0:
        return f"Center beat index={vw.beat_index}, sample={vw.center}"
    return f"Center sample={vw.center}"


def _plot_elgendi_width_gate(
    ax,
    vw: ViewWindow,
    ma_qrs: np.ndarray,
    ma_beat: np.ndarray,
    thr1: np.ndarray,
    refs: np.ndarray,
    preds: np.ndarray,
    cands: np.ndarray,
    accepted_starts: np.ndarray,
    accepted_ends: np.ndarray,
    rejected_starts: np.ndarray,
    rejected_ends: np.ndarray,
    w1_samples: int,
) -> None:
    t = vw.t
    ma_qrs_v = crop_signal(ma_qrs, vw)
    ma_beat_v = crop_signal(ma_beat, vw)
    thr1_v = crop_signal(thr1, vw)

    l1 = ax.plot(t, ma_qrs_v, color="tab:blue", linewidth=1.1, label="MA_QRS")[0]
    l2 = ax.plot(t, ma_beat_v, color="tab:gray", linewidth=1.0, linestyle="--", alpha=0.9, label="MA_Beat")[0]
    l3 = ax.plot(t, thr1_v, color="tab:purple", linewidth=1.0, alpha=0.9, label="THR1 (used)")[0]

    w1_ms = 1000.0 * float(w1_samples) / vw.fs if w1_samples > 0 else 0.0
    y0, y1 = ax.get_ylim()
    yr = max(1e-12, y1 - y0)
    y_text_rej = y0 + 0.86 * yr
    y_text_acc = y0 + 0.94 * yr

    for s, e in zip(np.asarray(rejected_starts, dtype=int), np.asarray(rejected_ends, dtype=int)):
        if (e <= vw.left) or (s >= vw.right):
            continue
        ls = max(s, vw.left)
        re = min(e, vw.right)
        lsec = (ls - vw.left) / vw.fs
        rsec = (re - vw.left) / vw.fs
        width_s = max(0, e - s)
        width_ms = 1000.0 * width_s / vw.fs
        ax.axvspan(lsec, rsec, color="tab:red", alpha=0.20)
        ax.text((lsec + rsec) * 0.5, y_text_rej, f"{width_ms:.0f}ms", color="tab:red", fontsize=7, ha="center")

    for s, e in zip(np.asarray(accepted_starts, dtype=int), np.asarray(accepted_ends, dtype=int)):
        if (e <= vw.left) or (s >= vw.right):
            continue
        ls = max(s, vw.left)
        re = min(e, vw.right)
        lsec = (ls - vw.left) / vw.fs
        rsec = (re - vw.left) / vw.fs
        width_s = max(0, e - s)
        width_ms = 1000.0 * width_s / vw.fs
        ax.axvspan(lsec, rsec, color="tab:green", alpha=0.20)
        ax.text((lsec + rsec) * 0.5, y_text_acc, f"{width_ms:.0f}ms", color="tab:green", fontsize=7, ha="center")

    # Draw a reference bar for the THR2 width criterion (W1).
    if w1_samples > 0 and t.size > 1:
        w1_sec = w1_samples / vw.fs
        total_sec = t[-1] - t[0]
        if w1_sec < total_sec:
            x0 = t[0] + 0.03 * total_sec
            x1 = x0 + w1_sec
            y_bar = y0 + 0.06 * yr
            ax.annotate(
                "",
                xy=(x0, y_bar),
                xytext=(x1, y_bar),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.2),
            )
            ax.text(
                0.5 * (x0 + x1),
                y_bar + 0.02 * yr,
                f"W1 = {w1_ms:.1f} ms",
                color="black",
                fontsize=8,
                ha="center",
                va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1.5),
            )

    refs_v = crop_indices(refs, vw)
    preds_v = crop_indices(preds, vw)
    cands_v = crop_indices(np.asarray(cands, dtype=int), vw)
    _draw_lines(ax, refs_v, preds_v, cands_v, vw)
    ax.set_ylabel("MA signals")
    ax.set_title(
        "Stage 4 - Width gate on MA signals: accepted/rejected blocks by THR2 (W1)"
    )
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend([l1, l2, l3], ["MA_QRS", "MA_Beat", "THR1 (used)"], loc="upper right", fontsize=8)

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
) -> np.ndarray:
    import matplotlib.pyplot as plt

    peaks, dbg = detect_elgendi_with_debug(
        raw,
        fs,
        threshold_mode=threshold_mode,
        b=b,
        tloc_sec=tloc_sec,
    )
    pred = np.asarray(peaks, dtype=int)

    fig, axes = plt.subplots(6, 1, figsize=(14, 19), sharex=True)
    fig.suptitle(
        f"Elgendi stages | mode={threshold_mode}, b={b}, tloc_sec={tloc_sec}\n{_make_legend_text(vw)}",
        fontsize=11,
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
        title="Stage 3 - MA comparison on the same scale (MA_QRS vs MA_Beat vs THR1)",
        prev_on_secondary=False,
    )

    _plot_elgendi_width_gate(
        axes[4],
        vw,
        np.asarray(dbg["ma_qrs"], dtype=float),
        np.asarray(dbg["ma_beat"], dtype=float),
        np.asarray(dbg["threshold"], dtype=float),
        refs,
        pred,
        np.asarray(dbg.get("raw_candidates", np.zeros(0, dtype=int)), dtype=int),
        np.asarray(dbg.get("accepted_block_starts", np.zeros(0, dtype=int)), dtype=int),
        np.asarray(dbg.get("accepted_block_ends", np.zeros(0, dtype=int)), dtype=int),
        np.asarray(dbg.get("rejected_block_starts", np.zeros(0, dtype=int)), dtype=int),
        np.asarray(dbg.get("rejected_block_ends", np.zeros(0, dtype=int)), dtype=int),
        int(dbg.get("w1_samples", 0)),
    )

    _plot_stage(
        axes[5],
        vw,
        crop_signal(dbg["bandpass"], vw),
        "Bandpass for localization",
        refs=refs,
        preds=pred,
        cands=np.asarray(dbg.get("raw_candidates", np.zeros(0, dtype=int)), dtype=int),
        prev=crop_signal(dbg["ma_qrs"], vw),
        prev_label="MA_QRS",
        title="Stage 5 - Candidate peaks + refined final peaks",
    )

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.96], h_pad=1.6)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return pred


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
) -> np.ndarray:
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

    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=True)
    fig.suptitle(
        "Pan-Tompkins stages | "
        f"mode={threshold_mode}, k={k}, gamma={gamma}, tloc_sec={tloc_sec}, twave={use_twave_discrimination}\n"
        f"{_make_legend_text(vw)}",
        fontsize=11,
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

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.96], h_pad=1.6)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return pred


def visualize_kf_proposed(
    raw: np.ndarray,
    refs: np.ndarray,
    fs: float,
    vw: ViewWindow,
    out_path: str,
    kf_params: dict[str, Any],
    show: bool,
) -> np.ndarray:
    import matplotlib.pyplot as plt

    peaks, dbg = detect_kf_with_debug(raw, fs, **kf_params)
    pred = np.asarray(peaks, dtype=int)
    cand = np.asarray(dbg.get("candidate_peaks", np.zeros(0, dtype=int)), dtype=int)

    mode = str(dbg.get("threshold_mode", kf_params.get("threshold_mode", "local_mad")))
    gamma = float(kf_params.get("gamma", 3.0))
    ws_ms = float(kf_params.get("ws_ms", 30.0))
    tloc_sec = float(kf_params.get("tloc_sec", 5.0))

    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=True)
    fig.suptitle(
        "KF proposed stages | "
        f"mode={mode}, gamma={gamma}, ws_ms={ws_ms}, tloc_sec={tloc_sec}\n"
        f"{_make_legend_text(vw)}",
        fontsize=11,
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
        crop_signal(dbg["state_xq1"], vw),
        "KF state xq1",
        refs=refs,
        preds=pred,
        cands=cand,
        prev=crop_signal(dbg["state_xq2"], vw),
        prev_label="KF state xq2",
        title="Stage 1 - KF QRS states (xq1 current + xq2 previous)",
        prev_on_secondary=False,
    )
    _plot_stage(
        axes[2],
        vw,
        crop_signal(dbg["eq"], vw),
        "QRS energy Eq",
        refs=refs,
        preds=pred,
        cands=cand,
        prev=crop_signal(dbg["state_xq1"], vw),
        prev_label="xq1",
        title="Stage 2 - Eq = xq1^2 + xq2^2",
    )
    _plot_stage(
        axes[3],
        vw,
        crop_signal(dbg["eq_s"], vw),
        "Smoothed Eq (Eq_s)",
        refs=refs,
        preds=pred,
        cands=cand,
        prev=crop_signal(dbg["eq"], vw),
        prev_label="Eq",
        title="Stage 3 - Smoothed QRS energy Eq_s",
    )
    _plot_stage(
        axes[4],
        vw,
        crop_signal(dbg["eq_s"], vw),
        "Eq_s",
        refs=refs,
        preds=pred,
        cands=cand,
        prev=crop_signal(dbg["local_median"], vw),
        prev_label="Local median",
        thr=crop_signal(dbg["threshold"], vw),
        thr_label="Threshold",
        title="Stage 4 - Thresholding + candidate/final peaks",
        prev_on_secondary=False,
    )

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.96], h_pad=1.6)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return pred


def visualize_rpeak_comparison(
    raw: np.ndarray,
    refs: np.ndarray,
    vw: ViewWindow,
    predictions: dict[str, np.ndarray],
    out_path: str,
    show: bool,
) -> None:
    """Compare label R-peaks and detector R-peaks across selected detectors."""
    import matplotlib.pyplot as plt

    if not predictions:
        return

    nrows = len(predictions) + 1
    fig_h = max(8, 2 + 2.6 * nrows)
    fig, axes = plt.subplots(nrows, 1, figsize=(14, fig_h), sharex=True)
    if nrows == 1:
        axes = [axes]

    fig.suptitle(
        f"R-peak comparison by detector\n{_make_legend_text(vw)}",
        fontsize=11,
    )

    t = vw.t
    raw_v = crop_signal(raw, vw)
    refs_v = crop_indices(refs, vw)

    # Row 0: reference-only overview
    axes[0].plot(t, raw_v, color="black", linewidth=1.0, label="Raw ECG")
    for r in refs_v:
        axes[0].axvline((r - vw.left) / vw.fs, color="tab:green", alpha=0.35, linewidth=1.0)
    axes[0].set_ylabel("ECG")
    axes[0].set_title(f"Reference labels only (n={refs_v.size} in window)")
    axes[0].grid(alpha=0.2, linestyle="--")
    axes[0].legend(loc="upper right", fontsize=8)

    for i, (name, preds) in enumerate(predictions.items(), start=1):
        ax = axes[i]
        pred_v = crop_indices(np.asarray(preds, dtype=int), vw)
        ax.plot(t, raw_v, color="black", linewidth=1.0, label="Raw ECG")
        _draw_lines(
            ax=ax,
            refs=refs_v,
            preds=pred_v,
            cands=np.zeros(0, dtype=int),
            vw=vw,
        )
        ax.set_ylabel("ECG")
        ax.set_title(f"{name}: labels={refs_v.size}, detected={pred_v.size} (window)")
        ax.grid(alpha=0.2, linestyle="--")
        ax.legend(["Raw ECG"], loc="upper right", fontsize=8)

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time (s)")

    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.96], h_pad=1.0)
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
    parser.add_argument("--window-sec", type=float, default=2.4, help="Visualization window length in seconds (used when --beats-in-window=0 or manual center)")
    parser.add_argument("--beats-in-window", type=int, default=3, help="Number of reference beats to include when centered by beat index (0 disables and uses --window-sec)")
    parser.add_argument("--out-dir", type=str, default="results/stage_viz")
    parser.add_argument("--show", action="store_true")

    parser.add_argument(
        "--detectors",
        type=str,
        default="elgendi,pan_tompkins",
        help="Comma-separated: elgendi,pan_tompkins,kf_proposed",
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
    parser.add_argument(
        "--kf-best-json",
        type=str,
        default="",
        help="Optional JSON path containing tuned KF params (e.g., results/kf_grid_search_small_best.json)",
    )
    parser.add_argument(
        "--no-rpeak-compare",
        action="store_true",
        help="disable the extra detector-vs-label R-peak comparison figure",
    )
    args = parser.parse_args()

    configure_matplotlib_text()

    record_path = resolve_record_path(args.data_dir, args.record)
    raw, fs, refs = load_signal_and_refs(record_path)
    vw = pick_window(
        refs=refs,
        n_samples=raw.size,
        fs=fs,
        beat_index=args.beat_index,
        window_sec=args.window_sec,
        center_sample=args.center_sample,
        beats_in_window=args.beats_in_window,
    )

    detectors = [x.strip() for x in args.detectors.split(",") if x.strip()]
    out_base = f"record_{os.path.basename(record_path)}_center_{vw.center}"
    prediction_map: dict[str, np.ndarray] = {}

    if "elgendi" in detectors:
        out_path = os.path.join(args.out_dir, f"{out_base}_elgendi.png")
        pred_elgendi = visualize_elgendi(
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
        prediction_map["elgendi"] = pred_elgendi
        print(f"Saved Elgendi figure: {out_path}")

    if "pan_tompkins" in detectors:
        out_path = os.path.join(args.out_dir, f"{out_base}_pan_tompkins.png")
        pred_pan = visualize_pan_tompkins(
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
        prediction_map["pan_tompkins"] = pred_pan
        print(f"Saved Pan-Tompkins figure: {out_path}")

    if "kf_proposed" in detectors:
        kf_params = load_kf_params_from_json(args.kf_best_json) if args.kf_best_json else {}
        out_path = os.path.join(args.out_dir, f"{out_base}_kf_proposed.png")
        pred_kf = visualize_kf_proposed(
            raw=raw,
            refs=refs,
            fs=fs,
            vw=vw,
            out_path=out_path,
            kf_params=kf_params,
            show=args.show,
        )
        prediction_map["kf_proposed"] = pred_kf
        if args.kf_best_json:
            print(f"Loaded KF params from: {args.kf_best_json}")
        print(f"Saved KF figure: {out_path}")

    if prediction_map and not args.no_rpeak_compare:
        out_path = os.path.join(args.out_dir, f"{out_base}_rpeak_compare.png")
        visualize_rpeak_comparison(
            raw=raw,
            refs=refs,
            vw=vw,
            predictions=prediction_map,
            out_path=out_path,
            show=args.show,
        )
        print(f"Saved R-peak comparison figure: {out_path}")


if __name__ == "__main__":
    main()
