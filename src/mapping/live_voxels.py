"""날면서 쌓는 복셀맵. 계산은 voxel_map.py의 TsdfMap과 같고, 스캔이 닿은 칸만 고쳐서 빠르다.

  python -m src.mapping.live_voxels data/scans/<폴더> --count 150      저장된 기록으로 속도와 정확도 확인 (언리얼 없이)
"""
import argparse
import queue
import threading
import time
from pathlib import Path
import numpy as np
from src.mapping.distance_map import VoxelSurface
from src.mapping.voxel_map import FREE, OCCUPIED, TsdfMap, load

SEEN = 1e-6                              # voxel_map.py와 같은 기준


class LiveMap(TsdfMap):
    """스캔이 올 때마다 고치는 복셀맵. state는 언제나 최신이다."""

    def __init__(self, voxel=0.1):
        super().__init__(voxel)
        self.total, self.weight, self.hits = (a.astype(np.float32) for a in (self.total, self.weight, self.hits))
        self.state = np.zeros(self.shape, np.uint8)
        self.count = 0

    def add(self, origin, points):
        # 스캔이 닿은 상자만 작은 지도로 계산한 다음 더한다
        far = np.linalg.norm(points - origin, axis=1)
        points = points[(far > 0.5) & np.isfinite(far)]
        if not len(points):
            return
        a = np.clip(np.floor((np.minimum(points.min(0), origin) - self.low) / self.voxel).astype(int) - 2, 0, self.shape)
        b = np.clip(np.ceil((np.maximum(points.max(0), origin) - self.low) / self.voxel).astype(int) + 2, 0, self.shape)
        if (b <= a).any():
            return
        part = TsdfMap(self.voxel, self.low + a * self.voxel, self.low + a * self.voxel + (b - a - 0.5) * self.voxel)
        part.integrate([(origin, points)])
        box, size = tuple(slice(i, j) for i, j in zip(a, b)), part.shape
        for mine, new in ((self.total, part.total), (self.weight, part.weight), (self.hits, part.hits)):
            mine.reshape(self.shape)[box] += new.reshape(size).astype(np.float32)
        state = self.state[box]
        state[self.weight.reshape(self.shape)[box] > SEEN] = FREE
        state[self.hits.reshape(self.shape)[box] > 0] = OCCUPIED
        self.count += 1


class LiveSurface(VoxelSurface):
    """날면서 만든 복셀맵에서 표면까지의 거리를 잰다. 계산은 다른 스레드가 해서 비행 명령이 늦어지지 않는다."""

    def __init__(self, reach=2.5):
        self.map, self.jobs, self.took = LiveMap(), queue.Queue(maxsize=4), []
        self.state, self.voxel, self.low = self.map.state, self.map.voxel, self.map.low
        self.reach, self.n, self.missed = reach, int(np.ceil(reach / self.voxel)) + 1, 0
        self.error = None
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            job = self.jobs.get()
            try:
                began = time.time()
                self.map.add(*job)
                self.took.append(time.time() - began)
            except Exception as e:               # 조용히 멈추지 않게 남겨 두고, 비행 쪽에서 확인한다
                self.error = e
            finally:
                self.jobs.task_done()

    def put(self, origin, points):
        if self.error:
            raise RuntimeError(f"복셀맵 계산이 멈춤: {self.error}")
        try:
            self.jobs.put_nowait((np.array(origin, float), np.array(points, float)))
        except queue.Full:
            self.missed += 1

    def ahead(self, p, way, half=0.45, tall=1.05):
        """p에서 way(수평 단위 벡터) 쪽 정면, 드론 몸통 폭 안에 있는 가장 가까운 표면까지의 거리. 없으면 None
        보강재가 2 m 간격이라 위아래로 1.05 m까지 본다. 그래야 보강재 사이에 서도 틈으로 들어가지 않는다."""
        cells = self.around(np.asarray(p, float))
        to = cells[(cells[:, 2] > 0.2) & (cells[:, 2] < 9.75)] - p       # 바닥과 천장은 정면의 벽이 아니다
        side = np.abs(to[:, :2] @ np.array([-way[1], way[0]]))
        front = to[:, :2] @ np.asarray(way, float)[:2]
        ok = (side < half) & (np.abs(to[:, 2]) < tall) & (front > 0)
        return float(front[ok].min() - self.voxel / 2) if ok.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--count", type=int, default=150)
    a = ap.parse_args()
    live, whole, rays, took = LiveMap(), TsdfMap(), [], []
    for ray in load(Path(a.folder), slice(0, a.count)):
        t = time.time()
        live.add(*ray)
        took.append(time.time() - t)
        rays.append(ray)
        if len(rays) == 15:
            whole.integrate(rays)
            rays = []
    if rays:
        whole.integrate(rays)
    state = whole.result()[2]
    same = (state == live.state).mean()
    print(f"스캔 {live.count}장, 한 장에 평균 {np.mean(took) * 1000:.0f} ms, 최대 {np.max(took) * 1000:.0f} ms")
    print(f"비행 뒤에 한꺼번에 만든 것과 같은 칸 {same:.4%}, 막힌 칸 {(state == OCCUPIED).sum():,} / {(live.state == OCCUPIED).sum():,}, 다른 칸 {(state != live.state).sum()}")


if __name__ == "__main__":
    main()
