"""학습에 쓰는 참조 행동 a*. 행동은 [전진, 회전]이고 -1~1이다 (2D라서 상하는 없다). 여러 드론을 한꺼번에 계산한다.

  distance  기준 논문(arXiv 2502.20326, VI-A)의 식. 장애물이 1 m 안에 들어오면 속도와 상관없이 물러난다.
  velocity  비교용. 다가가는 속도로 제동 거리를 계산해, 빠를수록 먼 곳에서 속도를 줄이고 방향을 튼다.
  potential 이 연구. 제동 거리를 포텐셜 함수 안에 넣는다. U = 1/2 eta (1/rho - 1/d0)^2, rho = d - (v tau + v^2/2a)

입력 (N: 드론 수, K: 장애물 수)
  goal   (N,)    목표 방향 (rad, 왼쪽이 +)
  d      (N, K)  장애물 표면까지 거리 (m, 드론 중심 기준)       side  (N, K)  장애물 방향 (rad)
  speed  (N, 2)  드론 속도 (앞, 왼쪽) m/s                       top   (N,)    그 비행의 최고 속도 m/s
"""
import numpy as np
from src.control.apf import A_BRAKE, D_STOP, K_D, TAU


def turn_away(side):
    """논문 식 20: 장애물 반대쪽으로 돈다. 옆이나 뒤에 있으면 0."""
    return np.where(np.abs(side) < np.pi / 2, np.where(side < 0, 0.5, -0.5) + side / np.pi, 0.0)


def attract(goal):
    return np.clip(np.cos(goal), 0, 1), np.clip(3 * goal / np.pi, -1, 1)


def distance_reference(goal, d, side, speed, top):
    forward, turn = attract(goal)
    k = d.argmin(1)[:, None]
    near, where = np.take_along_axis(d, k, 1)[:, 0], np.take_along_axis(side, k, 1)[:, 0]
    close = near < D_STOP
    return np.stack([np.where(close, -0.5 * np.cos(where), forward), np.where(close, turn_away(where), turn)], 1)


def velocity_reference(goal, d, side, speed, top):
    forward, turn = attract(goal)
    ahead = np.cos(side)
    closing = np.maximum(speed[:, :1] * ahead + speed[:, 1:] * np.sin(side), 0)       # 장애물 쪽으로 다가가는 속도
    allow = A_BRAKE * (-TAU + np.sqrt(TAU ** 2 + 2 * np.maximum(d - D_STOP, 0) / A_BRAKE))      # 멈출 수 있는 속도
    limit = allow - np.maximum(D_STOP - d, 0) - K_D * np.maximum(closing - allow, 0)
    limit = np.where(ahead > 0.1, limit / np.maximum(ahead, 0.1), np.inf).min(1)       # 앞쪽 장애물만 전진을 막는다
    move = np.minimum(forward * top, limit) / top
    safe = D_STOP + closing * TAU + closing ** 2 / (2 * A_BRAKE)                       # 회피를 시작하는 거리
    weight = np.clip((safe - d) / np.maximum(safe - D_STOP, 0.2), 0, 1) * (ahead > 0)
    k = weight.argmax(1)[:, None]
    w, where = np.take_along_axis(weight, k, 1)[:, 0], np.take_along_axis(side, k, 1)[:, 0]
    return np.stack([np.clip(move, -1, 1), np.clip((1 - w) * turn + w * turn_away(where), -1, 1)], 1)


def potential_reference(goal, d, side, speed, top, eta=1.0, d0=D_STOP):
    """멈춘 뒤 남는 거리로 만든 포텐셜의 힘과 목표가 당기는 힘을 합쳐, 그 방향으로 간다."""
    n = np.stack([np.cos(side), np.sin(side)], 2)                  # 장애물 방향
    v = np.maximum((speed[:, None] * n).sum(2), 0)                 # 다가가는 속도
    rho = np.maximum(d - (v * TAU + v ** 2 / (2 * A_BRAKE)), 0.3)  # 멈춘 뒤 남는 거리
    f = np.where(rho < d0, eta * (1 / rho - 1 / d0) / rho ** 2, 0)
    f = np.minimum(f, 2.0)                                         # 힘의 상한
    pull = np.stack([np.cos(goal), np.sin(goal)], 1)
    F = pull - (f[..., None] * n).sum(1)
    angle, size = np.arctan2(F[:, 1], F[:, 0]), np.minimum(np.linalg.norm(F, axis=1), 1)
    return np.stack([np.clip(size * np.cos(angle), -0.5, 1), np.clip(3 * angle / np.pi, -1, 1)], 1)


REFERENCES = {"distance": distance_reference, "velocity": velocity_reference, "potential": potential_reference}
