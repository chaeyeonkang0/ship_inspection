"""여러 벽을 동시에 고려하는 충돌 회피 (uav_inspection의 src/px4/lidar_wall.py multi와 같은 방법).

방향마다 가장 가까운 면을 찾고, 면마다 "멈출 수 있는 속도"까지만 허용한다.
"""
import numpy as np
from src.control.apf import A_BRAKE, K_D, TAU

HEIGHT_BAND = 0.6      # 드론 높이 ±이 범위의 점만 장애물로 본다 (m)
BIN_DEG, LOCAL_DEG = 5.0, 40.0
RANGE = 4.0


def nearest_faces(points):
    """드론 기준 점들 -> [(거리, 방향)], 면마다 하나."""
    pts = points[np.abs(points[:, 2]) < HEIGHT_BAND][:, :2]
    dist = np.linalg.norm(pts, axis=1)
    ok = (dist > 0.05) & (dist < RANGE)
    pts, dist = pts[ok], dist[ok]
    if not len(pts):
        return []
    bins = int(360 / BIN_DEG)
    idx = ((np.arctan2(pts[:, 1], pts[:, 0]) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    best = np.full(bins, np.inf)
    np.minimum.at(best, idx, dist)
    w, out = int(LOCAL_DEG / BIN_DEG), []
    for k in np.flatnonzero(np.isfinite(best)):
        around = [(k + j) % bins for j in range(-w, w + 1)]
        if around[int(np.argmin(best[around]))] != k:
            continue                                     # 같은 면의 비스듬한 부분
        near = np.flatnonzero(idx == k)
        near = near[np.argsort(dist[near])[:3]]
        n = (pts[near] / dist[near, None]).mean(axis=0)
        out.append((float(np.median(dist[near])), n / np.linalg.norm(n)))
    return out


def safe_velocity(v_des, v, faces, d_stop):
    """모든 면의 조건을 지키면서 v_des에 가장 가까운 수평 속도."""
    if not faces:
        return v_des
    dists, A = np.array([d for d, _ in faces]), np.array([n for _, n in faces])
    for i in range(len(A)):                              # 마주 보는 면은 방향을 정확히 반대로 맞춘다
        for j in range(i + 1, len(A)):
            if A[i] @ A[j] < -0.8:
                axis = (A[i] - A[j]) / np.linalg.norm(A[i] - A[j])
                A[i], A[j] = axis, -axis
    b = []
    for d, n in zip(dists, A):
        stop, opposite = d_stop, A @ n < -0.8
        if opposite.any():
            stop = min(d_stop, 0.5 * (d + dists[opposite].min()))      # 좁은 통로에서는 가운데
        room = max(d - stop, 0.0)
        allow = A_BRAKE * (-TAU + np.sqrt(TAU ** 2 + 2 * room / A_BRAKE))
        b.append(allow - max(stop - d, 0.0) - K_D * max(v @ n - allow, 0.0))
    b = np.array(b)
    ok = lambda u: np.all(A @ u <= b + 1e-6)
    if ok(v_des):
        return v_des
    options = [v_des - (n @ v_des - c) * n for n, c in zip(A, b)]
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            M = A[[i, j]]
            if abs(np.linalg.det(M)) > 1e-3:
                options.append(np.linalg.solve(M, b[[i, j]]))
    options = [u for u in options if ok(u)]
    if options:
        return min(options, key=lambda u: np.sum((u - v_des) ** 2))
    u = v_des.copy()                                     # 모두 지킬 수 없으면 어긴 정도를 고르게 줄인다
    for _ in range(100):
        over = np.maximum(A @ u - b, 0.0)
        if not over.any():
            break
        u = u - (over[:, None] * A).mean(axis=0)
    return u
