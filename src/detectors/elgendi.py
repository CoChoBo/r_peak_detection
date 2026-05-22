"""Elgendi(2013) 계열 이중 이동평균 기반 R-peak 검출기."""

from __future__ import annotations

import numpy as np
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


def _detect_rpeaks_internal(
    signal: np.ndarray,
    fs: float,
    threshold_mode: str = "offset_global",
    b: float = 0.08,
    tloc_sec: float = 5.0,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """
    Elgendi 계열 방식으로 R-peak를 검출한다.

    기본값(`offset_global`)은 논문 설명과 동일한 흐름을 따른다.

    1) 8~20Hz 대역통과
    2) 제곱 신호 생성
    3) MAQRS(W1=97ms), MAbeat(W2=611ms) 계산
    4) THR1 = MAbeat + a, a = b * mean(squared)
    5) MAQRS > THR1 인 연속 구간 생성
    6) 구간 폭이 W1 이상인 블록만 채택(THR2 = W1)
    7) 각 블록의 최대 절댓값 위치를 R-peak 후보로 선택
    8) refractory 제약 적용

    `threshold_mode`:
    - `offset_global`: 논문 기본식(전역 평균 기반 오프셋)
    - `offset_local`: 국소 평균 기반 오프셋 변형
    - `mad_local`: 국소 median/MAD 기반 임계값 변형
    """
    # 입력 신호를 1차원 실수 신호로 정리한다.
    x = as_1d_signal(signal)
    if x.size < 5 or fs <= 0:
        empty = np.zeros(0, dtype=int)
        debug = {
            "input_signal": x,
            "bandpass": np.zeros_like(x),
            "squared": np.zeros_like(x),
            "ma_qrs": np.zeros_like(x),
            "ma_beat": np.zeros_like(x),
            "threshold": np.zeros_like(x),
            "block_mask": np.zeros_like(x, dtype=bool),
            "block_starts": empty,
            "block_ends": empty,
            "accepted_block_starts": empty,
            "accepted_block_ends": empty,
            "rejected_block_starts": empty,
            "rejected_block_ends": empty,
            "w1_samples": 0,
            "raw_candidates": empty,
            "refined_candidates": empty,
            "peaks": empty,
        }
        return empty, debug

    # 1) QRS 에너지가 큰 8~20Hz 대역을 통과시킨다.
    bp = bandpass_filter(x, fs, low_hz=8.0, high_hz=20.0, order=2)

    # 2) 제곱으로 에너지 형태를 만든다.
    sq = bp * bp

    # 3) 논문 최적 파라미터:
    #    W1=97ms(대략 QRS 폭), W2=611ms(한 박동 에너지 추세)
    w1 = max(1, int(round(0.097 * fs)))
    w2 = max(w1 + 1, int(round(0.611 * fs)))
    if w1 % 2 == 0:
        w1 += 1
    if w2 % 2 == 0:
        w2 += 1

    ma_qrs = moving_average(sq, w1)
    ma_beat = moving_average(sq, w2)

    # 4) THR1 계산 방식 선택.
    if threshold_mode == "offset_global":
        # 논문식: a = b * mean(sq), THR1[n] = MAbeat[n] + a
        a = float(b) * float(np.mean(sq))
        thr1 = ma_beat + a
    elif threshold_mode == "offset_local":
        # 변형식: 국소 평균 에너지로 오프셋을 시간가변으로 만든다.
        local_w = max(3, int(round(tloc_sec * fs)))
        local_mean = moving_average(sq, local_w)
        thr1 = ma_beat + float(b) * local_mean
    elif threshold_mode == "mad_local":
        # 변형식: MAQRS 자체의 국소 robust 통계로 임계값을 만든다.
        local_w = max(3, int(round(tloc_sec * fs)))
        med, mad = local_median_mad(ma_qrs, local_w)
        thr1 = med + float(b) * mad
    else:
        raise ValueError(
            "Unknown threshold_mode. Use one of: "
            "'offset_global', 'offset_local', 'mad_local'."
        )

    # 5) MAQRS가 THR1을 넘는 연속 구간을 후보 블록으로 만든다.
    block_mask = ma_qrs > thr1
    blocks = contiguous_true_runs(block_mask)

    # 6) THR2 = W1: 블록 폭이 W1 이상인 경우만 QRS 블록으로 채택한다.
    candidates: list[int] = []
    accepted_block_starts: list[int] = []
    accepted_block_ends: list[int] = []
    rejected_block_starts: list[int] = []
    rejected_block_ends: list[int] = []
    for left, right in blocks:
        block_width = right - left
        if block_width < w1:
            rejected_block_starts.append(left)
            rejected_block_ends.append(right)
            continue
        accepted_block_starts.append(left)
        accepted_block_ends.append(right)

        # 7) 채택된 블록에서 |bp|가 최대인 지점을 R-peak 후보로 둔다.
        segment = bp[left:right]
        if segment.size == 0:
            continue
        loc = int(np.argmax(np.abs(segment)))
        candidates.append(left + loc)

    raw_candidates = np.asarray(candidates, dtype=int) if candidates else np.zeros(0, dtype=int)

    if not candidates:
        peaks = np.zeros(0, dtype=int)
        debug = {
            "input_signal": x,
            "bandpass": bp,
            "squared": sq,
            "ma_qrs": ma_qrs,
            "ma_beat": ma_beat,
            "threshold": thr1,
            "block_mask": block_mask.astype(bool),
            "block_starts": np.asarray([l for l, _ in blocks], dtype=int) if blocks else np.zeros(0, dtype=int),
            "block_ends": np.asarray([r for _, r in blocks], dtype=int) if blocks else np.zeros(0, dtype=int),
            "accepted_block_starts": np.asarray(accepted_block_starts, dtype=int),
            "accepted_block_ends": np.asarray(accepted_block_ends, dtype=int),
            "rejected_block_starts": np.asarray(rejected_block_starts, dtype=int),
            "rejected_block_ends": np.asarray(rejected_block_ends, dtype=int),
            "w1_samples": int(w1),
            "raw_candidates": raw_candidates,
            "refined_candidates": np.zeros(0, dtype=int),
            "peaks": peaks,
        }
        return peaks, debug

    # 후보 위치를 소폭 보정하고 refractory(약 200ms) 제약으로 중복 검출을 줄인다.
    refined = refine_candidates(
        candidates,
        signal=bp,
        search_radius=max(1, int(0.04 * fs)),
    )
    peaks = enforce_refractory(
        refined,
        score_signal=bp,
        min_distance=max(1, int(0.20 * fs)),
    )
    peaks = peaks.astype(int)
    debug = {
        "input_signal": x,
        "bandpass": bp,
        "squared": sq,
        "ma_qrs": ma_qrs,
        "ma_beat": ma_beat,
        "threshold": thr1,
        "block_mask": block_mask.astype(bool),
        "block_starts": np.asarray([l for l, _ in blocks], dtype=int) if blocks else np.zeros(0, dtype=int),
        "block_ends": np.asarray([r for _, r in blocks], dtype=int) if blocks else np.zeros(0, dtype=int),
        "accepted_block_starts": np.asarray(accepted_block_starts, dtype=int),
        "accepted_block_ends": np.asarray(accepted_block_ends, dtype=int),
        "rejected_block_starts": np.asarray(rejected_block_starts, dtype=int),
        "rejected_block_ends": np.asarray(rejected_block_ends, dtype=int),
        "w1_samples": int(w1),
        "raw_candidates": raw_candidates,
        "refined_candidates": refined.astype(int),
        "peaks": peaks,
    }
    return peaks, debug


def detect_rpeaks(
    signal: np.ndarray,
    fs: float,
    threshold_mode: str = "offset_global",
    b: float = 0.08,
    tloc_sec: float = 5.0,
) -> np.ndarray:
    peaks, _ = _detect_rpeaks_internal(
        signal=signal,
        fs=fs,
        threshold_mode=threshold_mode,
        b=b,
        tloc_sec=tloc_sec,
    )
    return peaks


def detect_rpeaks_with_debug(
    signal: np.ndarray,
    fs: float,
    threshold_mode: str = "offset_global",
    b: float = 0.08,
    tloc_sec: float = 5.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    peaks, debug = _detect_rpeaks_internal(
        signal=signal,
        fs=fs,
        threshold_mode=threshold_mode,
        b=b,
        tloc_sec=tloc_sec,
    )
    return peaks, debug if debug is not None else {}


def detect_rpeaks_offset_local(signal: np.ndarray, fs: float) -> np.ndarray:
    """국소 평균 기반 오프셋 임계값 변형."""
    return detect_rpeaks(signal, fs, threshold_mode="offset_local", b=0.08, tloc_sec=5.0)


def detect_rpeaks_mad_local(signal: np.ndarray, fs: float) -> np.ndarray:
    """국소 median/MAD 기반 임계값 변형."""
    return detect_rpeaks(signal, fs, threshold_mode="mad_local", b=3.0, tloc_sec=5.0)
