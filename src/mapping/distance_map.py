"""복셀맵에서 가장 가까운 장애물까지의 거리와 방향을 읽는다."""
import numpy as np
from src.sensors.scanner import SCANS

UNKNOWN, FREE, OCCUPIED = 0, 1, 2


def latest_map():
    maps = sorted(SCANS.glob("*/tsdf_map.npz"))
    if not maps:
        raise SystemExit("복셀맵이 없습니다. src.mapping.voxel_map을 먼저 실행하세요.")
    return maps[-1]


def covering_map(comps):
    """그 구획들을 모두 스캔한 복셀맵 가운데 가장 최근 것. 1번 구획만 스캔한 지도 등은 건너뛴다."""
    from src.planning.cad import FIRST, PITCH
    for path in sorted(SCANS.glob("*/tsdf_map.npz"), reverse=True):
        with np.load(path) as d:
            state, low, voxel = d["state"], d["origin"], float(d["voxel"])
        x = [int((FIRST + PITCH * (n - 1) - low[0]) / voxel) for n in comps]
        if all((state[i - 30:i + 30, 30:-30, 20:-20] == FREE).mean() > 0.5 for i in x):
            return path
    raise SystemExit(f"구획 {list(comps)}을 모두 스캔한 복셀맵이 없습니다. 먼저 전체를 스캔해 복셀맵을 만드세요.")


class DistanceMap:
    """비행 높이의 수평 거리 지도. 미확인 칸도 장애물로 본다."""

    def __init__(self, path, height, band=0.4, reach=6.0):
        with np.load(path) as d:
            state, self.voxel, low = d["state"], float(d["voxel"]), d["origin"]
        self.low = low[:2]
        a, b = (int(round((height + s - low[2]) / self.voxel)) for s in (-band, band))
        blocked = (state[:, :, a:b] != FREE).any(axis=2)
        # 칸마다 가장 가까운 막힌 칸까지의 거리 (x, y 축을 차례로 처리하면 정확한 값이 된다)
        n = int(reach / self.voxel)
        square = np.where(blocked, 0.0, (2 * reach) ** 2)
        for axis in (0, 1):
            wide = np.pad(square, [(n, n) if i == axis else (0, 0) for i in (0, 1)], constant_values=0.0)
            size, best = square.shape[axis], np.full_like(square, np.inf)
            for s in range(-n, n + 1):
                part = wide[n + s:n + s + size] if axis == 0 else wide[:, n + s:n + s + size]
                best = np.minimum(best, part + (s * self.voxel) ** 2)
            square = best
        # 칸 중심이 아니라 칸의 앞면까지의 거리로 바꾼다
        self.grid = np.maximum(np.sqrt(square) - self.voxel / 2, 0.0)

    def distance(self, p):
        """위치 p의 거리 (이웃 네 칸을 보간). 지도 밖은 0."""
        f = (np.asarray(p[:2]) - self.low) / self.voxel - 0.5
        i = np.floor(f).astype(int)
        if (i < 0).any() or (i + 1 >= self.grid.shape).any():
            return 0.0
        u, v = f - i
        g = self.grid[i[0]:i[0] + 2, i[1]:i[1] + 2]
        return float((g[0, 0] * (1 - v) + g[0, 1] * v) * (1 - u) + (g[1, 0] * (1 - v) + g[1, 1] * v) * u)

    def toward(self, p, h=0.15):
        """가장 가까운 장애물을 향하는 단위 벡터 (거리가 줄어드는 방향)."""
        g = np.array([self.distance(p[:2] - e) - self.distance(p[:2] + e) for e in np.eye(2) * h])
        return g / max(np.linalg.norm(g), 1e-6)


class VoxelSurface:
    """3D 복셀맵에서 막힌 칸의 표면까지의 거리를 정확히 잰다 (칸 중심이 아니라 정육면체의 겉면까지)."""

    def __init__(self, path, reach=2.0):
        with np.load(path) as d:
            self.state, self.voxel, self.low = d["state"], float(d["voxel"]), d["origin"]
        self.reach, self.n = reach, int(np.ceil(reach / self.voxel)) + 1

    def around(self, p, kind=OCCUPIED):
        """p 근처에서 kind인 칸들의 중심"""
        i = np.floor((p - self.low) / self.voxel).astype(int)
        a, b = np.maximum(i - self.n, 0), np.minimum(i + self.n + 1, self.state.shape)
        if (b <= a).any():
            return np.zeros((0, 3))
        return self.low + (np.argwhere(self.state[a[0]:b[0], a[1]:b[1], a[2]:b[2]] == kind) + a + 0.5) * self.voxel

    def nearest(self, p, kind=OCCUPIED):
        """(표면까지 거리, 그쪽을 향하는 단위 벡터). reach 안에 없으면 (reach, 0)."""
        p = np.asarray(p, float)
        c = self.around(p, kind)
        if not len(c):
            return self.reach, np.zeros(3)
        to = np.clip(p, c - self.voxel / 2, c + self.voxel / 2) - p
        d = np.linalg.norm(to, axis=1)
        k = d.argmin()
        if d[k] > self.reach:
            return self.reach, np.zeros(3)
        close = to[d < d[k] + 0.03]                      # 거의 같은 거리의 칸들을 평균해 면의 방향을 구한다
        way = close.mean(0)
        return float(d[k]), way / max(np.linalg.norm(way), 1e-9)

    def above_below(self, p, radius=0.6):
        """드론 몸통 폭 안에서 바로 위와 아래의 빈 거리"""
        to = self.around(np.asarray(p, float)) - p
        z = to[np.hypot(to[:, 0], to[:, 1]) < radius, 2]
        half = self.voxel / 2
        return min(z[z > 0].min(initial=self.reach + half) - half, self.reach), min((-z[z < 0]).min(initial=self.reach + half) - half, self.reach)
