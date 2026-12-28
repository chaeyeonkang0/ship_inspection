"""복셀맵에서 가장 가까운 장애물까지의 거리와 방향을 읽는다."""
import numpy as np
from src.sensors.scanner import SCANS

FREE = 1


def latest_map():
    maps = sorted(SCANS.glob("*/tsdf_map.npz"))
    if not maps:
        raise SystemExit("복셀맵이 없습니다. src.mapping.voxel_map을 먼저 실행하세요.")
    return maps[-1]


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
