"""다중 이벤트(P/QRS/T) 후보와 불확실성 최소화를 이용한 R-peak 검출기."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ._utils import (
    as_1d_signal,
    bandpass_filter,
    enforce_refractory,
    local_median_mad,
    moving_average,
    refine_candidates,
)


def _softmax(x: np.ndarray) -> np.ndarray:
    """수치적으로 안정적인 softmax 계산."""
    z = x - np.max(x)
    ez = np.exp(z)
    s = np.sum(ez)
    if s <= 0:
        return np.ones_like(x) / max(1, x.size)
    return ez / s


def _timing_uncertainty(
    dt: float | None,
    low: float,
    high: float,
    center: float,
    scale: float,
) -> float:
    """
    시간 간격 기반 불확실성 점수.

    - 값이 없으면(이벤트 짝을 못 찾으면) 기본 패널티를 준다.
    - 범위를 벗어나면 추가 패널티를 준다.
    """
    if dt is None:
        return 1.0

    # 중심값과의 차이를 정규화
    base = abs(dt - center) / max(scale, 1e-6)
    base = min(2.5, base)

    # 허용 구간 바깥이면 패널티를 더한다.
    if dt < low or dt > high:
        base += 0.8
    return float(base)


def _event_candidates(
    env: np.ndarray,
    fs: float,
    gamma: float,
    tloc_sec: float,
    min_distance_sec: float,
) -> np.ndarray:
    """국소 median/MAD 임계값으로 이벤트 후보 인덱스를 생성한다."""
    local_w = max(3, int(round(tloc_sec * fs)))
    med, mad = local_median_mad(env, local_w)
    tau = med + float(gamma) * mad
    min_dist = max(1, int(round(min_distance_sec * fs)))
    peaks, _ = find_peaks(env, height=tau, distance=min_dist)
    return peaks.astype(int)


def detect_rpeaks(
    signal: np.ndarray,
    fs: float,
    tloc_sec: float = 5.0,
    accept_uncertainty: float = 2.0,
) -> np.ndarray:
    """
    다중 이벤트 기반 R-peak 검출.

    아이디어:
    1) 서로 다른 창 길이의 이동평균으로 P/QRS/T 후보 이벤트를 만든다.
    2) "어떤 이벤트를 QRS로 볼 때"의 불확실성(시간 규칙 + 파형 규칙)을 계산한다.
    3) 불확실성이 낮은 후보만 QRS로 채택하며 순차적으로 추적한다.
    """
    # 입력 신호 정리
    x = as_1d_signal(signal)
    if x.size < 5 or fs <= 0:
        return np.zeros(0, dtype=int)

    # 1) 전처리:
    # - 넓은 대역 파형(broad)과 QRS 강조 대역(qrs band)을 각각 만든다.
    broad = bandpass_filter(x, fs, low_hz=0.5, high_hz=30.0, order=2)
    qrs_band = bandpass_filter(x, fs, low_hz=8.0, high_hz=20.0, order=2)

    # 2) 기본 envelope 생성
    env_base = moving_average(np.abs(broad), max(1, int(round(0.02 * fs))))
    env_qrs_base = moving_average(np.abs(qrs_band), max(1, int(round(0.02 * fs))))

    # 3) 이벤트별 이동평균 창:
    # - P는 상대적으로 짧고 완만
    # - QRS는 짧고 날카로운 에너지
    # - T는 비교적 넓은 형태
    w_p = max(1, int(round(0.09 * fs)))   # 약 90ms
    w_q = max(1, int(round(0.10 * fs)))   # 약 100ms
    w_t = max(1, int(round(0.18 * fs)))   # 약 180ms

    env_p = moving_average(env_base, w_p)
    env_q = moving_average(env_qrs_base, w_q)
    env_t = moving_average(env_base, w_t)

    # 4) 이벤트 배열 생성(각각의 후보 시점)
    cand_p = _event_candidates(env_p, fs, gamma=2.8, tloc_sec=tloc_sec, min_distance_sec=0.20)
    cand_q = _event_candidates(env_q, fs, gamma=2.5, tloc_sec=tloc_sec, min_distance_sec=0.16)
    cand_t = _event_candidates(env_t, fs, gamma=2.8, tloc_sec=tloc_sec, min_distance_sec=0.20)

    # QRS 후보가 거의 없으면 완화 임계값으로 보강
    if cand_q.size < 5:
        fallback_tau = float(np.percentile(env_q, 80))
        fb, _ = find_peaks(env_q, height=fallback_tau, distance=max(1, int(0.16 * fs)))
        cand_q = np.unique(np.concatenate([cand_q, fb.astype(int)]))

    # 5) 모든 이벤트 시점을 합쳐 "QRS 가설 후보"로 사용
    all_cand = np.unique(np.concatenate([cand_p, cand_q, cand_t]))
    if all_cand.size == 0:
        return np.zeros(0, dtype=int)

    selected: list[int] = []
    selected_unc: list[float] = []
    rr_hist: list[float] = []
    min_rr_samples = max(1, int(round(0.20 * fs)))

    for c in all_cand:
        c = int(c)

        # 5-1) 이벤트 타입 불확실성:
        # 현재 시점에서 P/QRS/T envelope 강도를 확률처럼 해석해 QRS 확신도를 계산한다.
        strength = np.array([env_p[c], env_q[c], env_t[c]], dtype=float)
        probs = _softmax(strength / (np.std(strength) + 1e-6))
        qrs_prob = float(probs[1])
        entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(3.0))
        src_unc = (1.0 - qrs_prob) + 0.3 * entropy

        # 5-2) 시간 규칙 불확실성:
        # - PR 간격: P가 QRS보다 앞에 위치
        # - RT 간격: T가 QRS보다 뒤에 위치
        p_before = cand_p[cand_p < c]
        t_after = cand_t[cand_t > c]

        dt_pr = ((c - int(p_before[-1])) / fs) if p_before.size else None
        dt_rt = ((int(t_after[0]) - c) / fs) if t_after.size else None

        # 대략적인 생리학적 범위 기반 점수
        pr_unc = _timing_uncertainty(dt_pr, low=0.06, high=0.25, center=0.16, scale=0.08)
        rt_unc = _timing_uncertainty(dt_rt, low=0.15, high=0.55, center=0.32, scale=0.12)

        # 5-3) RR 일관성 불확실성:
        # 이미 선택된 QRS가 있다면 RR의 급격한 변화를 패널티로 준다.
        rr_unc = 0.0
        if selected:
            rr = (c - selected[-1]) / fs
            if rr < 0.20:
                rr_unc = 2.5
            elif rr_hist:
                rr_ref = float(np.median(rr_hist))
                rr_unc = min(2.5, abs(rr - rr_ref) / (0.20 * rr_ref + 1e-6))

        # 5-4) 총 불확실성:
        # QRS 분류 확신 + PR/RT 시간관계 + RR 일관성을 함께 본다.
        total_unc = 0.50 * src_unc + 0.20 * pr_unc + 0.20 * rt_unc + 0.10 * rr_unc

        # 6) 선택 규칙:
        # - 불확실성이 충분히 낮을 때만 QRS로 채택
        # - 너무 가까운 후보는 더 낮은 불확실성 쪽으로 교체
        if total_unc > accept_uncertainty:
            continue

        if selected and (c - selected[-1]) < min_rr_samples:
            if total_unc < selected_unc[-1]:
                selected[-1] = c
                selected_unc[-1] = total_unc
            continue

        selected.append(c)
        selected_unc.append(float(total_unc))
        if len(selected) >= 2:
            rr_hist.append((selected[-1] - selected[-2]) / fs)
            rr_hist = rr_hist[-8:]

    if not selected:
        return np.zeros(0, dtype=int)

    # 마지막으로 QRS 대역 파형에서 국소 최대 절댓값으로 위치를 보정
    refined = refine_candidates(
        selected,
        signal=qrs_band,
        search_radius=max(1, int(round(0.05 * fs))),
    )
    peaks = enforce_refractory(
        refined,
        score_signal=qrs_band,
        min_distance=min_rr_samples,
    )
    return peaks.astype(int)
