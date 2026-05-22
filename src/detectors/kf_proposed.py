"""Kalman-filter-based R-peak detector (QRS energy thresholding)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import find_peaks

from ._utils import (
    as_1d_signal,
    contiguous_true_runs,
    local_median_mad,
    moving_average,
    refine_candidates,
)


def build_kf_matrices(
    fs: float,
    f_q: float = 18.0,
    zeta_q: float = 0.25,
    f_t: float = 3.0,
    zeta_t: float = 0.08,
    cq: float = 1.0,
    ct: float = 0.5,
    q_diag: tuple[float, float, float, float, float, float] = (1e-6, 1e-8, 5e-5, 5e-5, 2e-5, 2e-5),
    r_meas: float = 5e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build state-space matrices for a 6-state ECG model.

    State:
        x = [b, bdot, xq1, xq2, xt1, xt2]^T
    """
    dt = 1.0 / fs
    wq = 2.0 * np.pi * f_q
    wt = 2.0 * np.pi * f_t

    A = np.eye(6, dtype=float)

    # Baseline dynamics
    A[0, 0] = 1.0
    A[0, 1] = dt
    A[1, 1] = 1.0

    # QRS resonator dynamics
    A[2, 2] = 1.0
    A[2, 3] = dt
    A[3, 2] = -(wq**2) * dt
    A[3, 3] = 1.0 - 2.0 * zeta_q * wq * dt

    # T/P resonator dynamics
    A[4, 4] = 1.0
    A[4, 5] = dt
    A[5, 4] = -(wt**2) * dt
    A[5, 5] = 1.0 - 2.0 * zeta_t * wt * dt

    # Observation model: ECG = baseline + cq*QRS + ct*T/P
    H = np.array([[1.0, 0.0, cq, 0.0, ct, 0.0]], dtype=float)

    if len(q_diag) != 6:
        raise ValueError("q_diag must contain 6 elements.")
    Q = np.diag(np.asarray(q_diag, dtype=float))
    R = np.array([[float(r_meas)]], dtype=float)
    return A, H, Q, R


def kf_filter_signal(
    ecg: np.ndarray,
    A: np.ndarray,
    H: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Kalman filtering with Joseph covariance update form."""
    n = ecg.size
    x = np.zeros(6, dtype=float)
    P = np.eye(6, dtype=float)
    xs = np.zeros((n, 6), dtype=float)
    yhat = np.zeros(n, dtype=float)
    residual = np.zeros(n, dtype=float)
    s_arr = np.zeros(n, dtype=float)

    ht = H.T
    i6 = np.eye(6, dtype=float)

    for k in range(n):
        x_pred = A @ x
        p_pred = A @ P @ A.T + Q

        y_pred = float((H @ x_pred).item())
        e = float(ecg[k] - y_pred)
        s = float((H @ p_pred @ ht + R).item())
        kalman_gain = (p_pred @ ht) / max(s, 1e-12)

        x = x_pred + kalman_gain.flatten() * e
        kh = kalman_gain @ H
        P = (i6 - kh) @ p_pred @ (i6 - kh).T + kalman_gain @ R @ kalman_gain.T

        xs[k] = x
        yhat[k] = y_pred
        residual[k] = e
        s_arr[k] = s

    return xs, yhat, residual, s_arr


def _update_rr_limits(rr_history_s: list[float], rr_ok_history_s: list[float]) -> tuple[float, float, float]:
    """Update RR bounds used by adaptive refractory logic."""
    rr_avg1 = float(np.mean(rr_history_s)) if rr_history_s else 0.8
    rr_avg2 = float(np.mean(rr_ok_history_s)) if rr_ok_history_s else rr_avg1
    rr_low = 0.92 * rr_avg2
    rr_high = 1.16 * rr_avg2
    rr_missed = 1.66 * rr_avg2
    return rr_low, rr_high, rr_missed


def _mean_slope_around_peak(sig: np.ndarray, peak_idx: int, fs: float) -> float:
    """Mean absolute slope near a peak, used for T-wave suppression."""
    win = max(2, int(round(0.075 * fs)))
    left = max(1, int(peak_idx) - win)
    right = min(sig.size - 1, int(peak_idx) + 1)
    if right <= left:
        return 0.0
    return float(np.mean(np.abs(np.diff(sig[left:right]))))


def _adaptive_post_filter(
    candidates: np.ndarray,
    score_signal: np.ndarray,
    slope_signal: np.ndarray,
    fs: float,
    min_distance: int,
    use_rr_adaptive_refractory: bool,
    rr_refractory_ratio: float,
    rr_history_len: int,
    use_twave_suppression: bool,
    twave_rr_low_sec: float,
    twave_rr_high_sec: float,
    twave_slope_ratio: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Candidate post-filtering:
    1) adaptive refractory (RR-aware lockout),
    2) T-wave suppression in short-RR zone.
    """
    if candidates.size == 0:
        empty = np.zeros(0, dtype=int)
        return empty, {
            "post_candidates_sorted": empty,
            "post_dynamic_min_samples": empty,
            "post_twave_rejected": empty,
            "post_refractory_rejected": empty,
            "post_replaced_prev": empty,
        }

    ordered = np.sort(np.unique(candidates.astype(int)))
    accepted: list[int] = []
    twave_rejected: list[int] = []
    refractory_rejected: list[int] = []
    replaced_prev: list[int] = []
    dynamic_min_trace: list[int] = []

    rr_hist: list[float] = []
    rr_ok_hist: list[float] = []
    rr_low, rr_high, _ = _update_rr_limits(rr_hist, rr_ok_hist)
    last_qrs_slope = 0.0

    for p in ordered:
        if not accepted:
            accepted.append(int(p))
            last_qrs_slope = _mean_slope_around_peak(slope_signal, int(p), fs)
            dynamic_min_trace.append(int(min_distance))
            continue

        dyn_min = int(min_distance)
        if use_rr_adaptive_refractory and rr_hist:
            rr_ref = float(np.mean(rr_ok_hist if rr_ok_hist else rr_hist))
            rr_min_samples = int(round(max(0.0, rr_refractory_ratio) * rr_ref * fs))
            dyn_min = max(int(min_distance), rr_min_samples)
        dynamic_min_trace.append(int(dyn_min))

        prev = int(accepted[-1])
        dt_samples = int(p - prev)

        if dt_samples < dyn_min:
            if abs(float(score_signal[int(p)])) > abs(float(score_signal[prev])):
                accepted[-1] = int(p)
                replaced_prev.append(prev)
                last_qrs_slope = _mean_slope_around_peak(slope_signal, int(p), fs)
            else:
                refractory_rejected.append(int(p))
            continue

        if use_twave_suppression:
            rr_sec = dt_samples / fs
            if twave_rr_low_sec <= rr_sec <= twave_rr_high_sec:
                cur_slope = _mean_slope_around_peak(slope_signal, int(p), fs)
                ref_slope = last_qrs_slope if last_qrs_slope > 1e-12 else cur_slope
                if cur_slope < float(twave_slope_ratio) * ref_slope:
                    twave_rejected.append(int(p))
                    continue

        accepted.append(int(p))
        last_qrs_slope = _mean_slope_around_peak(slope_signal, int(p), fs)
        if len(accepted) >= 2:
            rr = (accepted[-1] - accepted[-2]) / fs
            rr_hist.append(float(rr))
            rr_hist = rr_hist[-max(1, int(rr_history_len)) :]
            if rr_low <= rr <= rr_high:
                rr_ok_hist.append(float(rr))
                rr_ok_hist = rr_ok_hist[-max(1, int(rr_history_len)) :]
            rr_low, rr_high, _ = _update_rr_limits(rr_hist, rr_ok_hist)

    return np.asarray(accepted, dtype=int), {
        "post_candidates_sorted": ordered.astype(int),
        "post_dynamic_min_samples": np.asarray(dynamic_min_trace, dtype=int),
        "post_twave_rejected": np.asarray(twave_rejected, dtype=int),
        "post_refractory_rejected": np.asarray(refractory_rejected, dtype=int),
        "post_replaced_prev": np.asarray(replaced_prev, dtype=int),
    }


def _detect_rpeaks_internal(
    signal: np.ndarray,
    fs: float,
    threshold_mode: str = "local_mad",
    gamma: float = 3.6,
    ws_ms: float = 30.0,
    tloc_sec: float = 5.0,
    min_width_ms: float = 30.0,
    min_distance_ms: float = 220.0,
    use_rr_adaptive_refractory: bool = True,
    rr_refractory_ratio: float = 0.22,
    rr_history_len: int = 8,
    use_twave_suppression: bool = True,
    twave_rr_low_ms: float = 200.0,
    twave_rr_high_ms: float = 360.0,
    twave_slope_ratio: float = 0.5,
    threshold_floor_quantile: float = 0.90,
    threshold_floor_ratio: float = 0.35,
    f_q: float = 18.0,
    zeta_q: float = 0.25,
    f_t: float = 3.0,
    zeta_t: float = 0.08,
    cq: float = 1.0,
    ct: float = 0.5,
    q_b: float = 1e-6,
    q_bdot: float = 1e-8,
    q_q1: float = 5e-5,
    q_q2: float = 5e-5,
    q_t1: float = 2e-5,
    q_t2: float = 2e-5,
    r_meas: float = 5e-3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Detect R-peaks from QRS-state energy.

    Eq[n] = xq1[n]^2 + xq2[n]^2
    Eq_s[n] = moving average of Eq
    threshold:
      - local_mad: local_median + gamma*local_MAD
      - global_mad: median + gamma*MAD
      - peak_mad: peak-amplitude median + gamma*MAD
      - peak_mad_floor: peak_mad with additional quantile floor
    """
    x = as_1d_signal(signal)
    if x.size < 5 or fs <= 0:
        empty = np.zeros(0, dtype=int)
        z = np.zeros_like(x, dtype=float)
        return empty, {
            "input_signal": x,
            "state_xq1": z,
            "state_xq2": z,
            "eq": z,
            "eq_s": z,
            "threshold": z,
            "local_median": z,
            "local_mad": z,
            "mask": np.zeros_like(x, dtype=bool),
            "candidate_peaks": empty,
            "peaks": empty,
            "accepted_run_starts": empty,
            "accepted_run_ends": empty,
            "rejected_run_starts": empty,
            "rejected_run_ends": empty,
            "ws_samples": 0,
            "min_width_samples": 0,
            "min_distance_samples": 0,
            "threshold_mode": threshold_mode,
            "use_rr_adaptive_refractory": use_rr_adaptive_refractory,
            "rr_refractory_ratio": rr_refractory_ratio,
            "rr_history_len": rr_history_len,
            "use_twave_suppression": use_twave_suppression,
            "twave_rr_low_ms": twave_rr_low_ms,
            "twave_rr_high_ms": twave_rr_high_ms,
            "twave_slope_ratio": twave_slope_ratio,
            "threshold_floor_quantile": threshold_floor_quantile,
            "threshold_floor_ratio": threshold_floor_ratio,
        }

    # 1) Kalman filtering
    A, H, Q, R = build_kf_matrices(
        fs=fs,
        f_q=f_q,
        zeta_q=zeta_q,
        f_t=f_t,
        zeta_t=zeta_t,
        cq=cq,
        ct=ct,
        q_diag=(q_b, q_bdot, q_q1, q_q2, q_t1, q_t2),
        r_meas=r_meas,
    )
    xs, _, _, _ = kf_filter_signal(x, A, H, Q, R)

    # 2) QRS-state energy
    eq = (xs[:, 2] ** 2) + (xs[:, 3] ** 2)

    # 3) Smoothing
    ws = max(1, int(round((ws_ms / 1000.0) * fs)))
    eq_s = moving_average(eq, ws)
    peak_distance = max(1, int(round((min_distance_ms / 1000.0) * fs)))

    # 4) Threshold
    if threshold_mode == "local_mad":
        local_w = max(3, int(round(tloc_sec * fs)))
        local_median, local_mad = local_median_mad(eq_s, local_w)
        threshold = local_median + float(gamma) * local_mad
        mask = eq_s > threshold
    elif threshold_mode == "global_mad":
        med = float(np.median(eq_s))
        mad = float(np.median(np.abs(eq_s - med))) + 1e-12
        threshold = np.full_like(eq_s, med + float(gamma) * mad, dtype=float)
        local_median = np.full_like(eq_s, med, dtype=float)
        local_mad = np.full_like(eq_s, mad, dtype=float)
        mask = eq_s > threshold
    elif threshold_mode in {"peak_mad", "peak_mad_floor"}:
        cand_peaks_for_threshold, _ = find_peaks(eq_s, distance=peak_distance)
        if cand_peaks_for_threshold.size > 0:
            peak_vals = eq_s[cand_peaks_for_threshold]
            med = float(np.median(peak_vals))
            mad = float(np.median(np.abs(peak_vals - med))) + 1e-12
        else:
            med = float(np.median(eq_s))
            mad = float(np.median(np.abs(eq_s - med))) + 1e-12
        tau = med + float(gamma) * mad
        if threshold_mode == "peak_mad_floor":
            q = float(np.clip(threshold_floor_quantile, 0.5, 0.9999))
            floor_base = float(np.quantile(eq_s, q))
            tau_floor = max(0.0, float(threshold_floor_ratio)) * floor_base
            tau = max(tau, tau_floor)
        threshold = np.full_like(eq_s, tau, dtype=float)
        local_median = np.full_like(eq_s, med, dtype=float)
        local_mad = np.full_like(eq_s, mad, dtype=float)
        mask = eq_s > threshold
    else:
        raise ValueError(
            "Unknown threshold_mode. Use one of: "
            "'local_mad', 'global_mad', 'peak_mad', 'peak_mad_floor'."
        )

    # 5) Candidate blocks and candidate peaks
    runs = contiguous_true_runs(mask)
    min_width = max(1, int(round((min_width_ms / 1000.0) * fs)))
    accepted_starts: list[int] = []
    accepted_ends: list[int] = []
    rejected_starts: list[int] = []
    rejected_ends: list[int] = []
    cand: list[int] = []

    for left, right in runs:
        if (right - left) < min_width:
            rejected_starts.append(int(left))
            rejected_ends.append(int(right))
            continue
        seg = eq_s[left:right]
        if seg.size == 0:
            rejected_starts.append(int(left))
            rejected_ends.append(int(right))
            continue
        accepted_starts.append(int(left))
        accepted_ends.append(int(right))
        cand.append(left + int(np.argmax(seg)))

    # 6) Position refinement on raw ECG, then refractory
    min_distance = peak_distance
    if cand:
        refined = refine_candidates(
            cand,
            signal=x,
            search_radius=max(1, int(round(0.08 * fs))),
        )
        peaks, post_dbg = _adaptive_post_filter(
            candidates=np.asarray(refined, dtype=int),
            score_signal=eq_s,
            slope_signal=x,
            fs=fs,
            min_distance=min_distance,
            use_rr_adaptive_refractory=use_rr_adaptive_refractory,
            rr_refractory_ratio=rr_refractory_ratio,
            rr_history_len=rr_history_len,
            use_twave_suppression=use_twave_suppression,
            twave_rr_low_sec=max(0.0, twave_rr_low_ms) / 1000.0,
            twave_rr_high_sec=max(0.0, twave_rr_high_ms) / 1000.0,
            twave_slope_ratio=twave_slope_ratio,
        )
    else:
        refined = np.zeros(0, dtype=int)
        peaks = np.zeros(0, dtype=int)
        post_dbg = {
            "post_candidates_sorted": np.zeros(0, dtype=int),
            "post_dynamic_min_samples": np.zeros(0, dtype=int),
            "post_twave_rejected": np.zeros(0, dtype=int),
            "post_refractory_rejected": np.zeros(0, dtype=int),
            "post_replaced_prev": np.zeros(0, dtype=int),
        }

    debug: dict[str, Any] = {
        "input_signal": x,
        "state_xq1": xs[:, 2].astype(float),
        "state_xq2": xs[:, 3].astype(float),
        "eq": eq.astype(float),
        "eq_s": eq_s.astype(float),
        "threshold": np.asarray(threshold, dtype=float),
        "local_median": np.asarray(local_median, dtype=float),
        "local_mad": np.asarray(local_mad, dtype=float),
        "mask": np.asarray(mask, dtype=bool),
        "candidate_peaks": np.asarray(cand, dtype=int),
        "refined_candidates": np.asarray(refined, dtype=int),
        "peaks": peaks.astype(int),
        "accepted_run_starts": np.asarray(accepted_starts, dtype=int),
        "accepted_run_ends": np.asarray(accepted_ends, dtype=int),
        "rejected_run_starts": np.asarray(rejected_starts, dtype=int),
        "rejected_run_ends": np.asarray(rejected_ends, dtype=int),
        "ws_samples": int(ws),
        "min_width_samples": int(min_width),
        "min_distance_samples": int(min_distance),
        "threshold_mode": threshold_mode,
        "use_rr_adaptive_refractory": bool(use_rr_adaptive_refractory),
        "rr_refractory_ratio": float(rr_refractory_ratio),
        "rr_history_len": int(rr_history_len),
        "use_twave_suppression": bool(use_twave_suppression),
        "twave_rr_low_ms": float(twave_rr_low_ms),
        "twave_rr_high_ms": float(twave_rr_high_ms),
        "twave_slope_ratio": float(twave_slope_ratio),
        "threshold_floor_quantile": float(threshold_floor_quantile),
        "threshold_floor_ratio": float(threshold_floor_ratio),
    }
    debug.update(post_dbg)
    return peaks.astype(int), debug


def detect_rpeaks(
    signal: np.ndarray,
    fs: float,
    threshold_mode: str = "local_mad",
    gamma: float = 3.6,
    ws_ms: float = 30.0,
    tloc_sec: float = 5.0,
    min_width_ms: float = 30.0,
    min_distance_ms: float = 220.0,
    use_rr_adaptive_refractory: bool = True,
    rr_refractory_ratio: float = 0.22,
    rr_history_len: int = 8,
    use_twave_suppression: bool = True,
    twave_rr_low_ms: float = 200.0,
    twave_rr_high_ms: float = 360.0,
    twave_slope_ratio: float = 0.5,
    threshold_floor_quantile: float = 0.90,
    threshold_floor_ratio: float = 0.35,
    f_q: float = 18.0,
    zeta_q: float = 0.25,
    f_t: float = 3.0,
    zeta_t: float = 0.08,
    cq: float = 1.0,
    ct: float = 0.5,
    q_b: float = 1e-6,
    q_bdot: float = 1e-8,
    q_q1: float = 5e-5,
    q_q2: float = 5e-5,
    q_t1: float = 2e-5,
    q_t2: float = 2e-5,
    r_meas: float = 5e-3,
) -> np.ndarray:
    peaks, _ = _detect_rpeaks_internal(
        signal=signal,
        fs=fs,
        threshold_mode=threshold_mode,
        gamma=gamma,
        ws_ms=ws_ms,
        tloc_sec=tloc_sec,
        min_width_ms=min_width_ms,
        min_distance_ms=min_distance_ms,
        use_rr_adaptive_refractory=use_rr_adaptive_refractory,
        rr_refractory_ratio=rr_refractory_ratio,
        rr_history_len=rr_history_len,
        use_twave_suppression=use_twave_suppression,
        twave_rr_low_ms=twave_rr_low_ms,
        twave_rr_high_ms=twave_rr_high_ms,
        twave_slope_ratio=twave_slope_ratio,
        threshold_floor_quantile=threshold_floor_quantile,
        threshold_floor_ratio=threshold_floor_ratio,
        f_q=f_q,
        zeta_q=zeta_q,
        f_t=f_t,
        zeta_t=zeta_t,
        cq=cq,
        ct=ct,
        q_b=q_b,
        q_bdot=q_bdot,
        q_q1=q_q1,
        q_q2=q_q2,
        q_t1=q_t1,
        q_t2=q_t2,
        r_meas=r_meas,
    )
    return peaks


def detect_rpeaks_with_debug(
    signal: np.ndarray,
    fs: float,
    threshold_mode: str = "local_mad",
    gamma: float = 3.6,
    ws_ms: float = 30.0,
    tloc_sec: float = 5.0,
    min_width_ms: float = 30.0,
    min_distance_ms: float = 220.0,
    use_rr_adaptive_refractory: bool = True,
    rr_refractory_ratio: float = 0.22,
    rr_history_len: int = 8,
    use_twave_suppression: bool = True,
    twave_rr_low_ms: float = 200.0,
    twave_rr_high_ms: float = 360.0,
    twave_slope_ratio: float = 0.5,
    threshold_floor_quantile: float = 0.90,
    threshold_floor_ratio: float = 0.35,
    f_q: float = 18.0,
    zeta_q: float = 0.25,
    f_t: float = 3.0,
    zeta_t: float = 0.08,
    cq: float = 1.0,
    ct: float = 0.5,
    q_b: float = 1e-6,
    q_bdot: float = 1e-8,
    q_q1: float = 5e-5,
    q_q2: float = 5e-5,
    q_t1: float = 2e-5,
    q_t2: float = 2e-5,
    r_meas: float = 5e-3,
) -> tuple[np.ndarray, dict[str, Any]]:
    return _detect_rpeaks_internal(
        signal=signal,
        fs=fs,
        threshold_mode=threshold_mode,
        gamma=gamma,
        ws_ms=ws_ms,
        tloc_sec=tloc_sec,
        min_width_ms=min_width_ms,
        min_distance_ms=min_distance_ms,
        use_rr_adaptive_refractory=use_rr_adaptive_refractory,
        rr_refractory_ratio=rr_refractory_ratio,
        rr_history_len=rr_history_len,
        use_twave_suppression=use_twave_suppression,
        twave_rr_low_ms=twave_rr_low_ms,
        twave_rr_high_ms=twave_rr_high_ms,
        twave_slope_ratio=twave_slope_ratio,
        threshold_floor_quantile=threshold_floor_quantile,
        threshold_floor_ratio=threshold_floor_ratio,
        f_q=f_q,
        zeta_q=zeta_q,
        f_t=f_t,
        zeta_t=zeta_t,
        cq=cq,
        ct=ct,
        q_b=q_b,
        q_bdot=q_bdot,
        q_q1=q_q1,
        q_q2=q_q2,
        q_t1=q_t1,
        q_t2=q_t2,
        r_meas=r_meas,
    )


def detect_rpeaks_global_mad(signal: np.ndarray, fs: float) -> np.ndarray:
    """Convenience wrapper: global median+MAD threshold mode."""
    return detect_rpeaks(signal, fs, threshold_mode="global_mad", gamma=3.6)
