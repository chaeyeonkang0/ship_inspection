"""CAD로 벽을 훑는 점검 경로를 만든다. 촬영 폭과 간격은 uav_inspection의 src/coverage/viewpoints.py와 같다."""
import numpy as np
from src.planning.cad import FIRST, PITCH

DISTANCE = 1.0                   # 가장 튀어나온 구조물에서 떨어지는 거리 (m)
FOV_H, FOV_V = 80.0, 60.0        # 카메라 시야각 (도)
OVERLAP = 0.2                    # 사진끼리 겹치는 비율
FLOOR, CEILING = 0.0, 9.93
WALLS = {"left": (1, 1), "right": (1, -1), "front": (0, 1), "back": (0, -1)}      # (축, 방향)


def footprint(distance=DISTANCE):
    return 2 * distance * np.tan(np.radians([FOV_H, FOV_V]) / 2)


def spread(low, high, size):
    """low~high를 size 크기의 화면으로 덮는 중심 위치들."""
    if high - low <= size:
        return np.array([(low + high) / 2])
    count = int(np.ceil((high - low - size) / (size * (1 - OVERLAP)) - 1e-9)) + 1
    return np.linspace(low + size / 2, high - size / 2, count)


def wall_sweeps(cad, comp, wall):
    """한 벽을 좌우로 왕복하며 위로 올라가는 경로. [(시작점, 끝점, 벽을 보는 방향)]"""
    axis, sign = WALLS[wall]
    other = 1 - axis
    keep = cad.standoff_plane(comp, axis, sign) - sign * DISTANCE
    low = cad.standoff_plane(comp, other, -1) + DISTANCE
    high = cad.standoff_plane(comp, other, 1) - DISTANCE
    face, out = np.zeros(2), []
    face[axis] = sign
    for i, z in enumerate(spread(FLOOR, CEILING, footprint()[1])):
        ends = np.zeros((2, 3))
        ends[:, axis], ends[:, other], ends[:, 2] = keep, (low, high)[::(-1) ** i], z
        out.append((ends[0], ends[1], face))
    return out


def wall_target(cad, comp, wall, count=5000):
    """점검해야 할 표면: 구획 안에서 그 벽을 향한 판과 보강재 앞면의 점들."""
    axis, sign = WALLS[wall]
    center = FIRST + PITCH * (comp - 1)
    p, n = cad.points, cad.normals
    plane = cad.standoff_plane(comp, axis, sign)
    depth = sign * (p[:, axis] - plane)
    ok = ((n[:, axis] * sign < -0.7) & (depth > -0.15) & (depth < 1.05) & (np.abs(p[:, 0] - center) < 5.02)
          & (p[:, 1] > -5.02) & (p[:, 1] < 4.92) & (p[:, 2] > FLOOR) & (p[:, 2] < CEILING))
    p, n = p[ok], n[ok]
    pick = np.random.default_rng(0).choice(len(p), min(count, len(p)), replace=False)
    return p[pick], n[pick]


def seen(occupied_at, target, normals, poses, reach=2.6):
    """촬영 자세들에서 실제로 보인 점. 시야각, 거리, 가려짐을 검사한다. poses: [(위치, 벽 방향)]"""
    done = np.zeros(len(target), bool)
    tan_h, tan_v = np.tan(np.radians([FOV_H, FOV_V]) / 2)
    for position, face in poses:
        i = np.flatnonzero(~done)
        ray = target[i] - position
        ahead = ray[:, :2] @ face
        side = np.abs(ray[:, :2] @ np.array([-face[1], face[0]]))
        ok = (ahead > 0.1) & (side < ahead * tan_h) & (np.abs(ray[:, 2]) < ahead * tan_v)
        ok &= np.linalg.norm(ray, axis=1) < reach
        i, ray = i[ok], ray[ok]
        if not len(i):
            continue
        end = target[i] + 0.12 * normals[i] - position           # 표면 바로 앞까지 막히지 않았는지
        t = np.linspace(0, 1, 36)[:, None, None]
        done[i[~occupied_at(position + t * end).any(axis=0)]] = True
    return done
