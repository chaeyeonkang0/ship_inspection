"""CAD(STL)를 복셀 지도로 바꾸고, 그 위에서 경로를 찾는다. 좌표는 선박 좌표(m)."""
import heapq
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

STL = ROOT / "model" / "8_comp_longs_v2.stl"
LOW, HIGH = np.array([-5.4, -5.4, -0.4]), np.array([76.4, 5.4, 10.4])
VOXEL = 0.1
PITCH, FIRST = 10.1, 0.1         # 구획 간격, 1번 구획 중심 x
STEPS = [(np.array(s), np.linalg.norm(s)) for s in np.ndindex(3, 3, 3) for s in [tuple(i - 1 for i in s)] if any(s)]


def surface_points(count=6_000_000):
    """CAD 표면에서 고르게 뽑은 점과 그 면의 바깥(빈 공간) 방향."""
    raw = STL.read_bytes()
    t = np.frombuffer(raw[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"].astype(float)
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(normal, axis=1)
    rng = np.random.default_rng(0)
    i = rng.choice(len(t), count, p=area / area.sum())
    r, s = np.sqrt(rng.random((count, 1))), rng.random((count, 1))
    return t[i, 0] * (1 - r) + t[i, 1] * r * (1 - s) + t[i, 2] * r * s, normal[i] / area[i, None]


class CadMap:
    def __init__(self):
        self.points, self.normals = surface_points()
        self.shape = tuple(np.round((HIGH - LOW) / VOXEL).astype(int))
        self.occupied = np.zeros(self.shape, bool)
        self.add(self.points - 0.01 * self.normals)      # 면이 칸 경계에 걸리면 철판 쪽 칸에 넣는다

    def index(self, p):
        return np.floor((np.asarray(p) - LOW) / VOXEL).astype(int)

    def inside(self, ijk):
        return np.all((ijk >= 0) & (ijk < self.shape), axis=-1)

    def add(self, points):
        ijk = self.index(points)
        self.occupied[tuple(ijk[self.inside(ijk)].T)] = True

    def near(self, radius):
        """막힌 칸에서 radius 안에 있는 칸."""
        n = int(np.ceil(radius / VOXEL))
        d2 = np.where(self.occupied, 0.0, np.inf).astype(np.float32)
        for axis in range(3):
            best = d2.copy()
            for s in range(1, n + 1):
                a, b = [slice(None)] * 3, [slice(None)] * 3
                a[axis], b[axis] = slice(s, None), slice(None, -s)
                a, b = tuple(a), tuple(b)
                best[a] = np.minimum(best[a], d2[b] + (s * VOXEL) ** 2)
                best[b] = np.minimum(best[b], d2[a] + (s * VOXEL) ** 2)
            d2 = best
        return d2 < radius ** 2

    def standoff_plane(self, comp, axis, sign):
        """구획 가운데에서 그 벽 쪽으로 가장 먼저 만나는 구조물 면의 좌표."""
        center = np.array([FIRST + PITCH * (comp - 1), 0.0, 5.0])
        other = 1 - axis
        i = self.index(center)
        view = np.moveaxis(self.occupied, (axis, other, 2), (0, 1, 2))
        half = int(3.5 / VOXEL)                          # 옆 벽과 바닥, 천장을 피한 범위
        block = view[:, i[other] - half:i[other] + half, self.index([0, 0, 0.5])[2]:self.index([0, 0, 9.4])[2]]
        hit = np.flatnonzero(block.any(axis=(1, 2)))
        k = hit[hit > i[axis]].min() if sign > 0 else hit[hit < i[axis]].max() + 1
        return LOW[axis] + k * VOXEL


def clear_line(blocked, a, b):
    n = int(np.abs(np.subtract(b, a)).max()) * 2 + 1
    p = np.round(np.linspace(a, b, n)).astype(int)
    return not blocked[tuple(p.T)].any()


def find_path(cad, blocked, start, goal):
    """A*로 막힌 칸(blocked)을 피해 가는 꺾은선. 길이 없으면 None."""
    a, b = tuple(cad.index(start)), tuple(cad.index(goal))
    if not (cad.inside(np.array(a)) and cad.inside(np.array(b))) or blocked[b]:
        return None
    if blocked[a]:                                       # 출발점이 여유 거리 안이면 가까운 빈 칸에서 시작
        r = 8
        lo = np.maximum(np.array(a) - r, 0)
        free = np.argwhere(~blocked[tuple(slice(l, x + r + 1) for l, x in zip(lo, a))]) + lo
        if not len(free):
            return None
        a = tuple(free[np.linalg.norm(free - a, axis=1).argmin()])
    if clear_line(blocked, a, b):
        return [np.asarray(goal, float)]
    goal_v = np.array(b)
    cost, came, queue, closed = {a: 0.0}, {}, [(0.0, a)], set()
    while queue:
        _, node = heapq.heappop(queue)
        if node == b:
            break
        if node in closed:
            continue
        closed.add(node)
        for step, length in STEPS:
            q = (node[0] + step[0], node[1] + step[1], node[2] + step[2])
            if not all(0 <= x < s for x, s in zip(q, cad.shape)) or blocked[q] or q in closed:
                continue
            g = cost[node] + length
            if g < cost.get(q, np.inf):
                cost[q], came[q] = g, node
                h = ((q[0] - goal_v[0]) ** 2 + (q[1] - goal_v[1]) ** 2 + (q[2] - goal_v[2]) ** 2) ** 0.5
                heapq.heappush(queue, (g + 1.5 * h, q))
    else:
        return None
    path = [b]
    while path[-1] != a:
        path.append(came[path[-1]])
    path.reverse()
    out, i = [], 0                                       # 곧게 갈 수 있는 곳은 중간 점을 없앤다
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not clear_line(blocked, path[i], path[j]):
            j -= 1
        out.append(LOW + (np.array(path[j]) + 0.5) * VOXEL)
        i = j
    out[-1] = np.asarray(goal, float)
    return out
