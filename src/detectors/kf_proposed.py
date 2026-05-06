"""QRS_detection.pdf(III-C) 기반 KF R-peak 검출기."""

from __future__ import annotations

import numpy as np

from ._utils import (
    as_1d_signal,
    contiguous_true_runs,
    enforce_refractory,
    local_median_mad,
    moving_average,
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
    6차 상태공간 행렬(A, H, Q, R)을 구성한다.

    상태벡터:
    x = [b, bdot, xq1, xq2, xt1, xt2]^T
    """
    dt = 1.0 / fs
    wq = 2.0 * np.pi * f_q
    wt = 2.0 * np.pi * f_t

    A = np.eye(6, dtype=float)

    # baseline 동역학
    A[0, 0] = 1.0
    A[0, 1] = dt
    A[1, 1] = 1.0

    # QRS 공진자 동역학
    A[2, 2] = 1.0
    A[2, 3] = dt
    A[3, 2] = -(wq**2) * dt
    A[3, 3] = 1.0 - 2.0 * zeta_q * wq * dt

    # T/P 공진자 동역학
    A[4, 4] = 1.0
    A[4, 5] = dt
    A[5, 4] = -(wt**2) * dt
    A[5, 5] = 1.0 - 2.0 * zeta_t * wt * dt

    # 관측행렬: ECG = baseline + cq*QRS + ct*T/P
    H = np.array([[1.0, 0.0, cq, 0.0, ct, 0.0]], dtype=float)

    # 공분산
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
    """Joseph form 공분산 갱신을 사용해 Kalman filtering을 수행한다."""
    n = ecg.size
    x = np.zeros(6, dtype=float)
    P = np.eye(6, dtype=float)
    xs = np.zeros((n, 6), dtype=float)
    yhat = np.zeros(n, dtype=float)
    residual = np.zeros(n, dtype=float)
    S_arr = np.zeros(n, dtype=float)

    HT = H.T
    I = np.eye(6, dtype=float)

    for k in range(n):
        # 예측
        x_pred = A @ x
        P_pred = A @ P @ A.T + Q

        # 갱신
        y_pred = float((H @ x_pred).item())
        e = float(ecg[k] - y_pred)
        S = float((H @ P_pred @ HT + R).item())
        K = (P_pred @ HT) / max(S, 1e-12)

        x = x_pred + K.flatten() * e

        KH = K @ H
        P = (I - KH) @ P_pred @ (I - KH).T + K @ R @ K.T

        xs[k] = x
        yhat[k] = y_pred
        residual[k] = e
        S_arr[k] = S

    return xs, yhat, residual, S_arr


def detect_rpeaks(
    signal: np.ndarray,
    fs: float,
    threshold_mode: str = "local_mad",
    gamma: float = 3.0,
    ws_ms: float = 30.0,
    tloc_sec: float = 5.0,
    min_width_ms: float = 30.0,
    min_distance_ms: float = 200.0,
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
    """
    KF 기반 R-peak 검출.

    QRS_detection.pdf 식(17)~(20)을 따른다.
    - Eq[n] = xq1[n]^2 + xq2[n]^2
    - Eq_s[n] = 짧은 이동평균(기본 30ms)
    - tau[n] = local_median + gamma*local_MAD (기본)
    """
    x = as_1d_signal(signal)
    if x.size < 5 or fs <= 0:
        return np.zeros(0, dtype=int)

    # 1) 상태공간 KF 수행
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

    # 2) QRS 에너지
    eq = (xs[:, 2] ** 2) + (xs[:, 3] ** 2)

    # 3) 짧은 평활화
    ws = max(1, int(round((ws_ms / 1000.0) * fs)))
    eq_s = moving_average(eq, ws)

    # 4) 임계값
    if threshold_mode == "local_mad":
        local_w = max(3, int(round(tloc_sec * fs)))
        med, mad = local_median_mad(eq_s, local_w)
        tau = med + float(gamma) * mad
        mask = eq_s > tau
    elif threshold_mode == "global_mad":
        med = float(np.median(eq_s))
        mad = float(np.median(np.abs(eq_s - med))) + 1e-12
        tau = med + float(gamma) * mad
        mask = eq_s > tau
    else:
        raise ValueError("Unknown threshold_mode. Use 'local_mad' or 'global_mad'.")

    # 5) 후보 구간 생성 후 구간별 1개 피크 선택
    runs = contiguous_true_runs(mask)
    cand: list[int] = []
    min_width = max(1, int(round((min_width_ms / 1000.0) * fs)))
    for left, right in runs:
        if (right - left) < min_width:
            continue
        seg = eq_s[left:right]
        if seg.size == 0:
            continue
        cand.append(left + int(np.argmax(seg)))

    if not cand:
        return np.zeros(0, dtype=int)

    # 6) refractory 제약
    min_distance = max(1, int(round((min_distance_ms / 1000.0) * fs)))
    peaks = enforce_refractory(
        np.asarray(cand, dtype=int),
        score_signal=eq_s,
        min_distance=min_distance,
    )
    return peaks.astype(int)


def detect_rpeaks_global_mad(signal: np.ndarray, fs: float) -> np.ndarray:
    """KF 에너지에 전역 median+MAD 임계값을 적용한 비교 모드."""
    return detect_rpeaks(signal, fs, threshold_mode="global_mad", gamma=3.0)

