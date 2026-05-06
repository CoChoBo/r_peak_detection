"""Pan-Tompkins 계열 R-peak 검출기."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from typing import Any

from ._utils import (
    as_1d_signal,
    bandpass_filter,
    contiguous_true_runs,
    enforce_refractory,
    local_median_mad,
    moving_average,
    refine_candidates,
)


def _update_rr_limits(rr_history_s: list[float], rr_ok_history_s: list[float]) -> tuple[float, float, float]:
    """논문 계수에 맞춰 RR 한계값(rr_low, rr_high, rr_missed)을 갱신한다."""
    rr_avg1 = float(np.mean(rr_history_s)) if rr_history_s else 0.8
    rr_avg2 = float(np.mean(rr_ok_history_s)) if rr_ok_history_s else rr_avg1
    rr_low = 0.92 * rr_avg2
    rr_high = 1.16 * rr_avg2
    rr_missed = 1.66 * rr_avg2
    return rr_low, rr_high, rr_missed


def _mean_slope_around_peak(sig: np.ndarray, peak_idx: int, fs: float) -> float:
    """
    피크 주변 평균 기울기(절댓값 평균)를 계산한다.

    T-wave 판별 규칙에서 사용하는 경사 비교용 값이다.
    """
    win = max(2, int(round(0.075 * fs)))  # 약 75ms 구간
    left = max(1, peak_idx - win)
    right = min(sig.size - 1, peak_idx + 1)
    if right <= left:
        return 0.0
    return float(np.mean(np.abs(np.diff(sig[left:right]))))


def _mwi_pipeline(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Pan-Tompkins 전처리 파이프라인.

    1) 5~15Hz 대역통과
    2) 5점 미분 근사
    3) 제곱
    4) 약 150ms 이동적분(MWI)
    """
    # QRS 대역을 강조하고 저주파/고주파 잡음을 줄인다.
    bp = bandpass_filter(x, fs, low_hz=5.0, high_hz=15.0, order=2)

    # 논문식 5점 미분:
    # y[n] = (1/8T) * (-x[n-2] - 2x[n-1] + 2x[n+1] + x[n+2])
    # 검출 위치에는 스케일(1/T) 영향이 없어 1/8 계수만 반영한다.
    d_kernel = np.array([-1.0, -2.0, 0.0, 2.0, 1.0], dtype=float) / 8.0
    d1 = np.convolve(bp, d_kernel, mode="same")

    # 큰 기울기를 더 강조하기 위해 제곱한다.
    squared = d1 * d1

    # QRS 폭에 맞춰 150ms 적분 파형을 만든다.
    mwi = moving_average(squared, window_samples=max(1, int(0.15 * fs)))
    return bp, mwi


def _mwi_pipeline_with_debug(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return bandpass, derivative, squared, and MWI signals for visualization."""
    bp = bandpass_filter(x, fs, low_hz=5.0, high_hz=15.0, order=2)
    d_kernel = np.array([-1.0, -2.0, 0.0, 2.0, 1.0], dtype=float) / 8.0
    d1 = np.convolve(bp, d_kernel, mode="same")
    squared = d1 * d1
    mwi = moving_average(squared, window_samples=max(1, int(0.15 * fs)))
    return bp, d1, squared, mwi


def _detect_dual_adaptive_with_debug(
    bp: np.ndarray,
    mwi: np.ndarray,
    fs: float,
    use_twave_discrimination: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dual-adaptive detector with candidate-level traces for visualization."""
    min_distance = max(1, int(0.20 * fs))
    cand_peaks, _ = find_peaks(mwi, distance=min_distance)
    if cand_peaks.size == 0:
        return np.zeros(0, dtype=int), {
            "cand_peaks": np.zeros(0, dtype=int),
            "qrs_pre_refine": np.zeros(0, dtype=int),
            "noise_peaks": np.zeros(0, dtype=int),
            "searchback_added": np.zeros(0, dtype=int),
            "twave_rejected": np.zeros(0, dtype=int),
            "th_i1_trace": np.full(mwi.shape, np.nan, dtype=float),
            "th_i2_trace": np.full(mwi.shape, np.nan, dtype=float),
            "th_f1_trace": np.full(mwi.shape, np.nan, dtype=float),
            "th_f2_trace": np.full(mwi.shape, np.nan, dtype=float),
            "peak_i_trace": np.full(mwi.shape, np.nan, dtype=float),
            "peak_f_trace": np.full(mwi.shape, np.nan, dtype=float),
        }

    init_end = min(len(mwi), int(2.0 * fs))
    init_mask = cand_peaks < init_end
    init_peaks = cand_peaks[init_mask] if np.any(init_mask) else cand_peaks[: min(5, cand_peaks.size)]

    abs_bp = np.abs(bp)
    if init_peaks.size > 0:
        spki = float(np.max(mwi[init_peaks]))
        npki = float(np.mean(mwi[init_peaks]))
        spkf = float(np.max(abs_bp[init_peaks]))
        npkf = float(np.mean(abs_bp[init_peaks]))
    else:
        spki = float(np.percentile(mwi, 90))
        npki = float(np.percentile(mwi, 25))
        spkf = float(np.percentile(abs_bp, 90))
        npkf = float(np.percentile(abs_bp, 25))

    th_i1 = npki + 0.25 * (spki - npki)
    th_i2 = 0.5 * th_i1
    th_f1 = npkf + 0.25 * (spkf - npkf)
    th_f2 = 0.5 * th_f1

    th_i1_trace = np.full(mwi.shape, np.nan, dtype=float)
    th_i2_trace = np.full(mwi.shape, np.nan, dtype=float)
    th_f1_trace = np.full(mwi.shape, np.nan, dtype=float)
    th_f2_trace = np.full(mwi.shape, np.nan, dtype=float)
    peak_i_trace = np.full(mwi.shape, np.nan, dtype=float)
    peak_f_trace = np.full(mwi.shape, np.nan, dtype=float)

    rr_hist: list[float] = []
    rr_ok_hist: list[float] = []
    rr_low, rr_high, rr_missed = _update_rr_limits(rr_hist, rr_ok_hist)

    qrs_candidates: list[int] = []
    noise_memory: list[tuple[int, float, float]] = []
    noise_peaks: list[int] = []
    searchback_added: list[int] = []
    twave_rejected: list[int] = []
    last_qrs_slope = 0.0

    for p in np.sort(cand_peaks):
        peak_i = float(mwi[p])
        peak_f = float(abs_bp[p])
        peak_i_trace[p] = peak_i
        peak_f_trace[p] = peak_f
        th_i1_trace[p] = th_i1
        th_i2_trace[p] = th_i2
        th_f1_trace[p] = th_f1
        th_f2_trace[p] = th_f2
        is_qrs = False

        if qrs_candidates:
            dt = (p - qrs_candidates[-1]) / fs
            if dt > rr_missed and noise_memory:
                missed_candidates = [n for n in noise_memory if n[0] > qrs_candidates[-1]]
                if missed_candidates:
                    m_idx, m_i, m_f = max(missed_candidates, key=lambda t: t[1])
                    if (m_i >= th_i2) and (m_f >= th_f2):
                        qrs_candidates.append(m_idx)
                        searchback_added.append(m_idx)
                        spki = 0.25 * m_i + 0.75 * spki
                        spkf = 0.25 * m_f + 0.75 * spkf
                        last_qrs_slope = _mean_slope_around_peak(bp, m_idx, fs)
                        noise_memory = [n for n in noise_memory if n[0] > m_idx]

        if (peak_i >= th_i1) and (peak_f >= th_f1):
            is_qrs = True
            spki = 0.125 * peak_i + 0.875 * spki
            spkf = 0.125 * peak_f + 0.875 * spkf
        elif (peak_i >= th_i2) and (peak_f >= th_f2):
            is_qrs = True
            spki = 0.25 * peak_i + 0.75 * spki
            spkf = 0.25 * peak_f + 0.75 * spkf
        else:
            npki = 0.125 * peak_i + 0.875 * npki
            npkf = 0.125 * peak_f + 0.875 * npkf
            noise_memory.append((int(p), peak_i, peak_f))
            noise_peaks.append(int(p))

        if is_qrs and use_twave_discrimination and qrs_candidates:
            rr_sec = (p - qrs_candidates[-1]) / fs
            if 0.20 <= rr_sec <= 0.36:
                cur_slope = _mean_slope_around_peak(bp, int(p), fs)
                ref_slope = last_qrs_slope if last_qrs_slope > 1e-12 else cur_slope
                if cur_slope < 0.5 * ref_slope:
                    is_qrs = False
                    twave_rejected.append(int(p))
                    npki = 0.125 * peak_i + 0.875 * npki
                    npkf = 0.125 * peak_f + 0.875 * npkf
                    noise_memory.append((int(p), peak_i, peak_f))
                    noise_peaks.append(int(p))

        if is_qrs:
            qrs_candidates.append(int(p))
            last_qrs_slope = _mean_slope_around_peak(bp, int(p), fs)

            if len(qrs_candidates) >= 2:
                rr = (qrs_candidates[-1] - qrs_candidates[-2]) / fs
                rr_hist.append(rr)
                rr_hist = rr_hist[-8:]
                if rr_low <= rr <= rr_high:
                    rr_ok_hist.append(rr)
                    rr_ok_hist = rr_ok_hist[-8:]
                rr_low, rr_high, rr_missed = _update_rr_limits(rr_hist, rr_ok_hist)

                if (rr < rr_low) or (rr > rr_high):
                    th_i1 *= 0.5
                    th_f1 *= 0.5
                    th_i2 = 0.5 * th_i1
                    th_f2 = 0.5 * th_f1

        th_i1 = npki + 0.25 * (spki - npki)
        th_i2 = 0.5 * th_i1
        th_f1 = npkf + 0.25 * (spkf - npkf)
        th_f2 = 0.5 * th_f1

    if not qrs_candidates:
        peaks = np.zeros(0, dtype=int)
    else:
        refined = refine_candidates(
            qrs_candidates,
            signal=bp,
            search_radius=max(1, int(0.08 * fs)),
        )
        peaks = enforce_refractory(refined, score_signal=bp, min_distance=min_distance).astype(int)

    debug = {
        "cand_peaks": cand_peaks.astype(int),
        "qrs_pre_refine": np.asarray(qrs_candidates, dtype=int),
        "noise_peaks": np.asarray(noise_peaks, dtype=int),
        "searchback_added": np.asarray(searchback_added, dtype=int),
        "twave_rejected": np.asarray(twave_rejected, dtype=int),
        "th_i1_trace": th_i1_trace,
        "th_i2_trace": th_i2_trace,
        "th_f1_trace": th_f1_trace,
        "th_f2_trace": th_f2_trace,
        "peak_i_trace": peak_i_trace,
        "peak_f_trace": peak_f_trace,
    }
    return peaks, debug


def _detect_global_mad_with_debug(
    bp: np.ndarray,
    mwi: np.ndarray,
    fs: float,
    k: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    min_distance = max(1, int(0.20 * fs))
    med = float(np.median(mwi))
    mad = float(np.median(np.abs(mwi - med))) + 1e-12
    tau = med + float(k) * mad
    threshold = np.full_like(mwi, tau, dtype=float)

    cand, _ = find_peaks(mwi, height=tau, distance=min_distance)
    if cand.size == 0:
        peaks = np.zeros(0, dtype=int)
        debug = {
            "threshold": threshold,
            "cand_peaks": np.zeros(0, dtype=int),
            "refined_candidates": np.zeros(0, dtype=int),
        }
        return peaks, debug

    refined = refine_candidates(
        cand,
        signal=bp,
        search_radius=max(1, int(0.08 * fs)),
    )
    peaks = enforce_refractory(refined, score_signal=bp, min_distance=min_distance).astype(int)
    debug = {
        "threshold": threshold,
        "cand_peaks": cand.astype(int),
        "refined_candidates": refined.astype(int),
    }
    return peaks, debug


def _detect_local_mad_with_debug(
    bp: np.ndarray,
    mwi: np.ndarray,
    fs: float,
    gamma: float,
    tloc_sec: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    min_distance = max(1, int(0.20 * fs))
    local_w = max(3, int(round(tloc_sec * fs)))
    med, mad = local_median_mad(mwi, local_w)
    tau = med + float(gamma) * mad

    mask = mwi > tau
    runs = contiguous_true_runs(mask)
    cand: list[int] = []
    min_width = max(1, int(0.04 * fs))
    for left, right in runs:
        if (right - left) < min_width:
            continue
        seg = mwi[left:right]
        if seg.size == 0:
            continue
        cand.append(left + int(np.argmax(seg)))

    if not cand:
        peaks = np.zeros(0, dtype=int)
        debug = {
            "local_median": med,
            "local_mad": mad,
            "threshold": tau,
            "cand_peaks": np.zeros(0, dtype=int),
            "refined_candidates": np.zeros(0, dtype=int),
        }
        return peaks, debug

    refined = refine_candidates(
        cand,
        signal=bp,
        search_radius=max(1, int(0.08 * fs)),
    )
    peaks = enforce_refractory(refined, score_signal=bp, min_distance=min_distance).astype(int)
    debug = {
        "local_median": med,
        "local_mad": mad,
        "threshold": tau,
        "cand_peaks": np.asarray(cand, dtype=int),
        "refined_candidates": refined.astype(int),
    }
    return peaks, debug


def _detect_dual_adaptive(
    bp: np.ndarray,
    mwi: np.ndarray,
    fs: float,
    use_twave_discrimination: bool,
) -> np.ndarray:
    """
    원 논문 계열 이중 임계값 방식.

    - 적분 신호: SPKI/NPKI -> THRESHOLDI1/I2
    - 필터 신호: SPKF/NPKF -> THRESHOLDF1/F2
    - RR 기반 search-back 포함
    - 선택적으로 T-wave 판별(200~360ms + slope 비교) 포함
    """
    min_distance = max(1, int(0.20 * fs))
    cand_peaks, _ = find_peaks(mwi, distance=min_distance)
    if cand_peaks.size == 0:
        return np.zeros(0, dtype=int)

    # 초기 2초 구간 피크로 상태값(SPK/NPK)을 시작한다.
    init_end = min(len(mwi), int(2.0 * fs))
    init_mask = cand_peaks < init_end
    init_peaks = cand_peaks[init_mask] if np.any(init_mask) else cand_peaks[: min(5, cand_peaks.size)]

    abs_bp = np.abs(bp)
    if init_peaks.size > 0:
        spki = float(np.max(mwi[init_peaks]))
        npki = float(np.mean(mwi[init_peaks]))
        spkf = float(np.max(abs_bp[init_peaks]))
        npkf = float(np.mean(abs_bp[init_peaks]))
    else:
        spki = float(np.percentile(mwi, 90))
        npki = float(np.percentile(mwi, 25))
        spkf = float(np.percentile(abs_bp, 90))
        npkf = float(np.percentile(abs_bp, 25))

    th_i1 = npki + 0.25 * (spki - npki)
    th_i2 = 0.5 * th_i1
    th_f1 = npkf + 0.25 * (spkf - npkf)
    th_f2 = 0.5 * th_f1

    rr_hist: list[float] = []
    rr_ok_hist: list[float] = []
    rr_low, rr_high, rr_missed = _update_rr_limits(rr_hist, rr_ok_hist)

    qrs_candidates: list[int] = []
    noise_memory: list[tuple[int, float, float]] = []
    last_qrs_slope = 0.0

    for p in np.sort(cand_peaks):
        peak_i = float(mwi[p])
        peak_f = float(abs_bp[p])
        is_qrs = False

        # RR이 너무 길어졌으면(누락 의심) 저장해둔 노이즈 피크 중 최대값을 search-back 한다.
        if qrs_candidates:
            dt = (p - qrs_candidates[-1]) / fs
            if dt > rr_missed and noise_memory:
                missed_candidates = [n for n in noise_memory if n[0] > qrs_candidates[-1]]
                if missed_candidates:
                    m_idx, m_i, m_f = max(missed_candidates, key=lambda t: t[1])
                    if (m_i >= th_i2) and (m_f >= th_f2):
                        qrs_candidates.append(m_idx)
                        spki = 0.25 * m_i + 0.75 * spki
                        spkf = 0.25 * m_f + 0.75 * spkf
                        last_qrs_slope = _mean_slope_around_peak(bp, m_idx, fs)
                        noise_memory = [n for n in noise_memory if n[0] > m_idx]

        # 1차/2차 임계값 통과 여부를 먼저 판단한다.
        if (peak_i >= th_i1) and (peak_f >= th_f1):
            is_qrs = True
            spki = 0.125 * peak_i + 0.875 * spki
            spkf = 0.125 * peak_f + 0.875 * spkf
        elif (peak_i >= th_i2) and (peak_f >= th_f2):
            is_qrs = True
            spki = 0.25 * peak_i + 0.75 * spki
            spkf = 0.25 * peak_f + 0.75 * spkf
        else:
            npki = 0.125 * peak_i + 0.875 * npki
            npkf = 0.125 * peak_f + 0.875 * npkf
            noise_memory.append((int(p), peak_i, peak_f))

        # T-wave 판별:
        # 직전 QRS 이후 200~360ms 구간 피크는 현재 slope가 직전 QRS slope의 절반 미만이면 T-wave로 간주한다.
        if is_qrs and use_twave_discrimination and qrs_candidates:
            rr_sec = (p - qrs_candidates[-1]) / fs
            if 0.20 <= rr_sec <= 0.36:
                cur_slope = _mean_slope_around_peak(bp, int(p), fs)
                ref_slope = last_qrs_slope if last_qrs_slope > 1e-12 else cur_slope
                if cur_slope < 0.5 * ref_slope:
                    is_qrs = False
                    npki = 0.125 * peak_i + 0.875 * npki
                    npkf = 0.125 * peak_f + 0.875 * npkf
                    noise_memory.append((int(p), peak_i, peak_f))

        if is_qrs:
            qrs_candidates.append(int(p))
            last_qrs_slope = _mean_slope_around_peak(bp, int(p), fs)

            # RR 통계를 갱신해 다음 임계값/누락 탐색 판단에 사용한다.
            if len(qrs_candidates) >= 2:
                rr = (qrs_candidates[-1] - qrs_candidates[-2]) / fs
                rr_hist.append(rr)
                rr_hist = rr_hist[-8:]
                if rr_low <= rr <= rr_high:
                    rr_ok_hist.append(rr)
                    rr_ok_hist = rr_ok_hist[-8:]
                rr_low, rr_high, rr_missed = _update_rr_limits(rr_hist, rr_ok_hist)

                # 리듬이 불규칙하면 감도를 올리기 위해 1차 임계값을 절반으로 낮춘다.
                if (rr < rr_low) or (rr > rr_high):
                    th_i1 *= 0.5
                    th_f1 *= 0.5
                    th_i2 = 0.5 * th_i1
                    th_f2 = 0.5 * th_f1

        # 매 반복마다 현재 SPK/NPK로 임계값을 다시 계산한다.
        th_i1 = npki + 0.25 * (spki - npki)
        th_i2 = 0.5 * th_i1
        th_f1 = npkf + 0.25 * (spkf - npkf)
        th_f2 = 0.5 * th_f1

    if not qrs_candidates:
        return np.zeros(0, dtype=int)

    # 후보 인덱스를 원 파형 위치에 더 가깝게 보정한 뒤 refractory 제약을 다시 적용한다.
    refined = refine_candidates(
        qrs_candidates,
        signal=bp,
        search_radius=max(1, int(0.08 * fs)),
    )
    return enforce_refractory(refined, score_signal=bp, min_distance=min_distance).astype(int)


def _detect_global_mad(bp: np.ndarray, mwi: np.ndarray, fs: float, k: float) -> np.ndarray:
    """전역 robust 임계값 방식: tau = median(mwi) + k * MAD(mwi)."""
    min_distance = max(1, int(0.20 * fs))
    med = float(np.median(mwi))
    mad = float(np.median(np.abs(mwi - med))) + 1e-12
    tau = med + float(k) * mad

    cand, _ = find_peaks(mwi, height=tau, distance=min_distance)
    if cand.size == 0:
        return np.zeros(0, dtype=int)

    refined = refine_candidates(
        cand,
        signal=bp,
        search_radius=max(1, int(0.08 * fs)),
    )
    return enforce_refractory(refined, score_signal=bp, min_distance=min_distance).astype(int)


def _detect_local_mad(
    bp: np.ndarray,
    mwi: np.ndarray,
    fs: float,
    gamma: float,
    tloc_sec: float,
) -> np.ndarray:
    """국소 robust 임계값 방식: tau[n] = local_median[n] + gamma * local_MAD[n]."""
    min_distance = max(1, int(0.20 * fs))
    local_w = max(3, int(round(tloc_sec * fs)))
    med, mad = local_median_mad(mwi, local_w)
    tau = med + float(gamma) * mad

    # 임계값을 넘는 연속 구간을 만든 뒤 구간별 1개 피크를 뽑는다.
    mask = mwi > tau
    runs = contiguous_true_runs(mask)
    cand: list[int] = []
    min_width = max(1, int(0.04 * fs))
    for left, right in runs:
        if (right - left) < min_width:
            continue
        seg = mwi[left:right]
        if seg.size == 0:
            continue
        cand.append(left + int(np.argmax(seg)))

    if not cand:
        return np.zeros(0, dtype=int)

    refined = refine_candidates(
        cand,
        signal=bp,
        search_radius=max(1, int(0.08 * fs)),
    )
    return enforce_refractory(refined, score_signal=bp, min_distance=min_distance).astype(int)


def detect_rpeaks(
    signal: np.ndarray,
    fs: float,
    threshold_mode: str = "dual_adaptive",
    k: float = 3.0,
    gamma: float = 3.0,
    tloc_sec: float = 5.0,
    use_twave_discrimination: bool = True,
) -> np.ndarray:
    """
    Pan-Tompkins 계열 R-peak 검출 함수.

    `threshold_mode`:
    - `dual_adaptive`: 원 논문 계열 SPKI/NPKI + SPKF/NPKF
    - `global_mad`: 전역 median+MAD 임계값
    - `local_mad`: 국소 median+MAD 임계값

    참고:
    - T-wave 판별은 `dual_adaptive` 모드에서만 적용된다.
    """
    # 입력을 1차원 실수 신호로 정리하고 NaN/Inf를 제거한다.
    x = as_1d_signal(signal)
    if x.size < 5 or fs <= 0:
        return np.zeros(0, dtype=int)

    bp, mwi = _mwi_pipeline(x, fs)

    if threshold_mode == "dual_adaptive":
        return _detect_dual_adaptive(bp, mwi, fs, use_twave_discrimination=use_twave_discrimination)
    if threshold_mode == "global_mad":
        return _detect_global_mad(bp, mwi, fs, k=k)
    if threshold_mode == "local_mad":
        return _detect_local_mad(bp, mwi, fs, gamma=gamma, tloc_sec=tloc_sec)

    raise ValueError(
        "Unknown threshold_mode. Use one of: "
        "'dual_adaptive', 'global_mad', 'local_mad'."
    )


def detect_rpeaks_with_debug(
    signal: np.ndarray,
    fs: float,
    threshold_mode: str = "dual_adaptive",
    k: float = 3.0,
    gamma: float = 3.0,
    tloc_sec: float = 5.0,
    use_twave_discrimination: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return Pan-Tompkins peaks and stage-wise debug signals for visualization."""
    x = as_1d_signal(signal)
    if x.size < 5 or fs <= 0:
        empty = np.zeros(0, dtype=int)
        return empty, {
            "input_signal": x,
            "bandpass": np.zeros_like(x),
            "derivative": np.zeros_like(x),
            "squared": np.zeros_like(x),
            "mwi": np.zeros_like(x),
            "mode": threshold_mode,
            "peaks": empty,
        }

    bp, d1, squared, mwi = _mwi_pipeline_with_debug(x, fs)

    mode_debug: dict[str, Any]
    if threshold_mode == "dual_adaptive":
        peaks, mode_debug = _detect_dual_adaptive_with_debug(
            bp,
            mwi,
            fs,
            use_twave_discrimination=use_twave_discrimination,
        )
    elif threshold_mode == "global_mad":
        peaks, mode_debug = _detect_global_mad_with_debug(bp, mwi, fs, k=k)
    elif threshold_mode == "local_mad":
        peaks, mode_debug = _detect_local_mad_with_debug(
            bp,
            mwi,
            fs,
            gamma=gamma,
            tloc_sec=tloc_sec,
        )
    else:
        raise ValueError(
            "Unknown threshold_mode. Use one of: "
            "'dual_adaptive', 'global_mad', 'local_mad'."
        )

    debug: dict[str, Any] = {
        "input_signal": x,
        "bandpass": bp,
        "derivative": d1,
        "squared": squared,
        "mwi": mwi,
        "mode": threshold_mode,
        "peaks": peaks.astype(int),
    }
    debug.update(mode_debug)
    return peaks.astype(int), debug


def detect_rpeaks_original(signal: np.ndarray, fs: float) -> np.ndarray:
    """원 논문 계열 이중 임계값(SPKI/NPKI) + T-wave 판별 모드."""
    return detect_rpeaks(signal, fs, threshold_mode="dual_adaptive", use_twave_discrimination=True)


def detect_rpeaks_pt(signal: np.ndarray, fs: float) -> np.ndarray:
    """전역 median+MAD 임계값 모드(고정 k=3)."""
    return detect_rpeaks(signal, fs, threshold_mode="global_mad", k=3.0)


def detect_rpeaks_ptpp(signal: np.ndarray, fs: float) -> np.ndarray:
    """국소 median+MAD 임계값 모드(고정 gamma=3, Tloc=5초)."""
    return detect_rpeaks(signal, fs, threshold_mode="local_mad", gamma=3.0, tloc_sec=5.0)
