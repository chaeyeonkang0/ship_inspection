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
FAR = 14.0                               # 이보다 먼 점은 쓰지 않는다 (m). 한 구획의 대각선보다 조금 짧다


class LiveMap(TsdfMap):
    """스캔이 올 때마다 고치는 복셀맵. state는 언제나 최신이다."""

    def __init__(self, voxel=0.1):
        super().__init__(voxel)
        self.total, self.weight, self.hits = (a.astype(np.float32) for a in (self.total, self.weight, self.hits))
        self.state = np.zeros(self.shape, np.uint8)
        self.count = 0

    def add(self, origin, points):
        """TsdfMap.integrate와 같은 식. 스캔이 닿은 상자 안에서만, 32비트로 계산한다. FAR보다 먼 점은 다가갔을 때 다시 보이므로 뺀다."""
        ray = points - origin
        far = np.linalg.norm(ray, axis=1)
        ok = (far > 0.5) & (far < FAR)
        points, ray, far = points[ok], ray[ok], far[ok]
        if not len(points):
            return
        v, shape = self.voxel, np.array(self.shape)
        a = np.clip(np.floor((np.minimum(points.min(0), origin) - self.low) / v).astype(int) - 2, 0, shape)
        b = np.clip(np.ceil((np.maximum(points.max(0), origin) - self.low) / v).astype(int) + 2, 0, shape)
        if (b <= a).any():
            return
        size, base = b - a, self.low + a * v
        whole = int(size.prod())

        def cells(p):                                # p: 상자 모서리에서 칸 단위로 잰 위치
            c = np.floor(p).astype(np.int32)
            inside = (c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 2] >= 0) & (c[:, 0] < size[0]) & (c[:, 1] < size[1]) & (c[:, 2] < size[2])
            return c, inside

        def flat(c):
            return (c[:, 0] * size[1] + c[:, 1]) * size[2] + c[:, 2]
        c, ok = cells((points + 0.01 * ray / far[:, None] - base) / v)       # 맞은 칸 (1 cm 뒤쪽)
        hits = np.bincount(flat(c[ok]), minlength=whole)
        c, ok = cells((points - base) / v)                                   # 같은 칸에 맞은 광선은 하나로 묶는다
        _, group, n = np.unique(flat(c[ok]), return_inverse=True, return_counts=True)
        end = np.stack([np.bincount(group, points[ok][:, k]) for k in range(3)], 1) / n[:, None]
        way = end - origin
        depth = np.linalg.norm(way, axis=1)
        way /= depth[:, None]
        steps = np.ceil((depth + self.behind) / v).astype(int)
        which = np.repeat(np.arange(len(depth)), steps)
        along = ((np.arange(len(which)) - np.repeat(np.cumsum(steps) - steps, steps) + 0.5) * v).astype(np.float32)
        way32, start = way.astype(np.float32), ((origin - base) / v).astype(np.float32)
        c, ok = cells(start + way32[which] * (along / np.float32(v))[:, None])
        c, which = c[ok], which[ok]
        near = along[ok] > depth[which] - self.trunc - 2 * v                 # 표면에서 멀면 거리는 trunc로 잘리므로 자세히 재지 않는다
        sdf = np.full(len(c), self.trunc, np.float32)
        sdf[near] = np.einsum("ij,ij->i", (end[which[near]] - base - (c[near] + 0.5) * v), way[which[near]])
        ok = sdf > -self.behind
        c, which, sdf = flat(c[ok]), which[ok], sdf[ok]
        w = (n / np.maximum(depth, 1.0) ** 2)[which]
        w = np.where(sdf < 0, w * (1 + sdf / self.behind), w)
        weight, total = np.bincount(c, w, whole), np.bincount(c, w * np.minimum(sdf, self.trunc), whole)
        box = tuple(slice(i, j) for i, j in zip(a, b))
        for mine, new in ((self.total, total), (self.weight, weight), (self.hits, hits)):
            mine.reshape(self.shape)[box] += new.reshape(size).astype(np.float32)
        weight, hits, state = weight.reshape(size), hits.reshape(size), self.state[box]
        state[(weight > 0) & (state == 0) & (self.weight.reshape(self.shape)[box] > SEEN)] = FREE
        state[hits > 0] = OCCUPIED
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
        rays.append((ray[0], ray[1][np.linalg.norm(ray[1] - ray[0], axis=1) < FAR]))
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
