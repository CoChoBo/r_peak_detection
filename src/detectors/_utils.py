"""R-peak 검출기 공통 유틸 함수 모음."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt


def as_1d_signal(signal: np.ndarray) -> np.ndarray:
    """입력을 유한한(float64) 1차원 신호로 정리한다."""
    x = np.asarray(signal, dtype=float).squeeze()
    if x.ndim != 1:
        raise ValueError("signal must be 1D after squeeze.")
    if x.size == 0:
        return x
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    order: int = 2,
) -> np.ndarray:
    """0-위상(양방향) Butterworth 대역통과 필터."""
    if fs <= 0:
        raise ValueError("fs must be positive.")

    nyq = 0.5 * fs
    low = max(low_hz / nyq, 1e-5)
    high = min(high_hz / nyq, 0.99)
    if low >= high:
        return signal - np.mean(signal)

    b, a = butter(order, [low, high], btype="band")
    padlen = 3 * (max(len(a), len(b)) - 1)
    if signal.size <= padlen:
        return signal - np.mean(signal)
    return filtfilt(b, a, signal)


def moving_average(signal: np.ndarray, window_samples: int) -> np.ndarray:
    """동일 길이(`same`) 컨볼루션 기반 중심 이동평균."""
    w = int(max(1, window_samples))
    if w == 1:
        return signal.copy()
    kernel = np.ones(w, dtype=float) / w
    return np.convolve(signal, kernel, mode="same")


def contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """True인 연속 구간을 [start, end) 쌍으로 반환한다."""
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for i, flag in enumerate(mask):
        if flag and not in_run:
            in_run = True
            start = i
        elif not flag and in_run:
            runs.append((start, i))
            in_run = False
    if in_run:
        runs.append((start, mask.size))
    return runs


def local_median_mad(signal: np.ndarray, window_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """
    국소 구간에서 median/MAD를 계산한다.

    MAD는 같은 창에서 median(|x - median(x)|)로 계산한다.
    """
    w = int(max(3, window_samples))
    if w % 2 == 0:
        w += 1
    med = median_filter(signal, size=w, mode="nearest")
    mad = median_filter(np.abs(signal - med), size=w, mode="nearest")
    mad = np.maximum(mad, 1e-12)
    return med, mad


def refine_candidates(
    candidates: Iterable[int],
    signal: np.ndarray,
    search_radius: int,
) -> np.ndarray:
    """후보 피크를 국소 창 내 최대 절댓값 위치로 보정한다."""
    n = signal.size
    if n == 0:
        return np.zeros(0, dtype=int)

    radius = int(max(1, search_radius))
    refined: list[int] = []
    for c in candidates:
        c = int(c)
        left = max(0, c - radius)
        right = min(n, c + radius + 1)
        if right <= left:
            continue
        local = signal[left:right]
        peak_local_idx = int(np.argmax(np.abs(local)))
        refined.append(left + peak_local_idx)

    if not refined:
        return np.zeros(0, dtype=int)
    return np.unique(np.asarray(refined, dtype=int))


def enforce_refractory(
    peaks: np.ndarray,
    score_signal: np.ndarray,
    min_distance: int,
) -> np.ndarray:
    """refractory 구간 내에서는 score가 큰 피크 1개만 남긴다."""
    if peaks.size == 0:
        return peaks.astype(int)

    min_dist = int(max(1, min_distance))
    ordered = np.sort(peaks.astype(int))
    kept: list[int] = [int(ordered[0])]

    for p in ordered[1:]:
        if p - kept[-1] >= min_dist:
            kept.append(int(p))
            continue
        if abs(score_signal[p]) > abs(score_signal[kept[-1]]):
            kept[-1] = int(p)

    return np.asarray(kept, dtype=int)
