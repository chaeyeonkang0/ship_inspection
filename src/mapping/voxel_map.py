"""라이다 스캔으로 TSDF 복셀맵을 만든다 (Voxblox와 같은 방식을 numpy로 구현한 것).

  python -m src.mapping.voxel_map                 가장 최근 스캔
  python -m src.mapping.voxel_map data/scans/폴더명    지정한 스캔
  --voxel 0.2   복셀 크기 (기본 0.1 m)      --show   결과 그림 창 열기

각 복셀에는 가장 가까운 표면까지의 거리(tsdf)와 신뢰도(weight)가 쌓인다.
결과는 스캔 폴더에 저장:
  tsdf_map.npz   tsdf, weight, state(0 미확인 / 1 빈 공간 / 2 막힘), origin, voxel
  occupied.ply   막힌 복셀 중심점 (CloudCompare, MeshLab, Blender에서 열림)
  tsdf_map.png   미리보기
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

LOW = np.array([-5.4, -5.4, -0.4])       # 지도 범위 (선박 좌표, m)
HIGH = np.array([76.4, 5.4, 10.4])
UNKNOWN, FREE, OCCUPIED = 0, 1, 2


class TsdfMap:
    def __init__(self, voxel=0.1, low=LOW, high=HIGH):
        self.voxel, self.low = voxel, np.asarray(low, float)
        self.shape = tuple(np.ceil((np.asarray(high) - self.low) / voxel).astype(int))
        self.trunc = 3 * voxel           # 표면 앞쪽으로 거리를 기록하는 범위
        self.behind = voxel              # 표면 뒤쪽. 철판이 얇아 옆 구획을 침범하지 않게 짧게 둔다
        size = int(np.prod(self.shape))
        self.total, self.weight, self.hits = np.zeros(size), np.zeros(size), np.zeros(size)

    def index(self, points):
        """복셀 번호와 범위 안 여부."""
        ijk = np.floor((points - self.low) / self.voxel).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        return ijk, ok

    def flat(self, ijk):
        return (ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.shape[2] + ijk[:, 2]

    def merge(self, points):
        """같은 복셀에 맞은 광선을 하나로 묶는다 (Voxblox의 merged 방식)."""
        ijk, ok = self.index(points)
        points = points[ok]
        _, inv, n = np.unique(self.flat(ijk[ok]), return_inverse=True, return_counts=True)
        mean = np.stack([np.bincount(inv, points[:, a]) for a in range(3)], 1) / n[:, None]
        return mean, n

    def integrate(self, rays):
        """rays: [(라이다 위치, 점들)] 여러 장을 한꺼번에 누적."""
        o, p, n, cells = [], [], [], []
        for origin, points in rays:
            # 맞은 칸을 센다. 표면이 칸 경계에 걸리면 같은 벽이 앞뒤 칸으로 갈리므로
            # 광선 방향으로 1 cm 밀어 항상 표면 뒤쪽(철판) 칸에 넣는다
            ray = points - origin
            inside = points + 0.01 * ray / np.linalg.norm(ray, axis=1, keepdims=True)
            cell, ok = self.index(inside)
            cells.append(self.flat(cell[ok]))
            m, count = self.merge(points)
            o.append(np.repeat(origin[None], len(m), 0)); p.append(m); n.append(count)
        self.hits += np.bincount(np.concatenate(cells), minlength=len(self.hits))
        o, p, n = np.concatenate(o), np.concatenate(p), np.concatenate(n)
        depth = np.linalg.norm(p - o, axis=1)
        good = depth > 0.5
        o, p, n, depth = o[good], p[good], n[good], depth[good]
        direction = (p - o) / depth[:, None]
        # 광선을 따라 복셀 간격으로 표본을 뽑는다
        steps = np.ceil((depth + self.behind) / self.voxel).astype(int)
        ray = np.repeat(np.arange(len(depth)), steps)
        k = np.arange(len(ray)) - np.repeat(np.cumsum(steps) - steps, steps)
        ijk, ok = self.index(o[ray] + direction[ray] * ((k + 0.5) * self.voxel)[:, None])
        ray, ijk = ray[ok], ijk[ok]
        center = self.low + (ijk + 0.5) * self.voxel
        sdf = np.einsum("ij,ij->i", p[ray] - center, direction[ray])     # 표면 앞 +, 뒤 -
        ok = sdf > -self.behind
        ray, ijk, sdf = ray[ok], ijk[ok], sdf[ok]
        w = n[ray] / np.maximum(depth[ray], 1.0) ** 2
        w = np.where(sdf < 0, w * (1 + sdf / self.behind), w)            # 표면 뒤는 신뢰도를 줄인다
        idx, size = self.flat(ijk), len(self.total)
        self.total += np.bincount(idx, w * np.minimum(sdf, self.trunc), size)
        self.weight += np.bincount(idx, w, size)

    def result(self):
        seen = self.weight > 1e-6
        tsdf = np.full(len(self.total), np.nan, np.float32)
        tsdf[seen] = self.total[seen] / self.weight[seen]
        state = np.zeros(len(tsdf), np.uint8)
        state[seen] = FREE
        # tsdf 값으로 막힘을 정하면, 비스듬히 본 바닥과 천장은 광선 방향 거리가 실제보다 길어 놓친다
        state[self.hits > 0] = OCCUPIED
        return (tsdf.reshape(self.shape), self.weight.astype(np.float32).reshape(self.shape),
                state.reshape(self.shape))


def load(folder, part=slice(None)):
    """frames.npz -> 스캔별 (라이다 위치, 선박 좌표 점들)"""
    with np.load(folder / "frames.npz") as d:
        poses = d["poses"]
        for i in range(len(poses))[part]:
            T = poses[i]
            yield T[:3, 3], d[f"points_{i}"].astype(float) @ T[:3, :3].T + T[:3, 3]


def integrate_part(folder, voxel, part):
    """스캔 일부만 누적한다. TSDF는 합으로 쌓이므로 나눠 계산해 더해도 결과가 같다."""
    m, batch = TsdfMap(voxel), []
    for ray in load(folder, part):
        batch.append(ray)
        if len(batch) == 30:
            m.integrate(batch)
            batch = []
    if batch:
        m.integrate(batch)
    return m.total, m.weight, m.hits


def write_ply(path, points):
    z = points[:, 2]
    t = ((z - z.min()) / max(np.ptp(z), 1e-6) * 255).astype(np.uint8)
    data = np.empty(len(points), [("p", "<f4", 3), ("c", "u1", 3)])
    data["p"], data["c"] = points, np.stack([t, np.full_like(t, 120), 255 - t], 1)
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    path.write_bytes(head.encode() + data.tobytes())


def draw(path, state, low, voxel, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colors = ["#9a9a9a", "#e8f1fa", "#b3261e"]
    high = low + np.array(state.shape) * voxel
    at = lambda axis, v: int((v - low[axis]) / voxel)
    views = [("Top view, height 5 m (through the openings)", state[:, :, at(2, 5.0)].T, (0, 1)),
             ("Side view, y = 0", state[:, at(1, 0.0), :].T, (0, 2)),
             ("Top view, height 2 m (on the stiffeners)", state[:, :, at(2, 2.03)].T, (0, 1))]
    fig, axes = plt.subplots(3, 1, figsize=(15, 8))
    for ax, (title, image, (a, b)) in zip(axes, views):
        ax.imshow(image, origin="lower", cmap=ListedColormap(colors), vmin=0, vmax=2,
                  interpolation="nearest", extent=(low[a], high[a], low[b], high[b]))
        ax.set_title(title); ax.set_xlabel("x (m)"); ax.set_ylabel("yz"[b - 1] + " (m)")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, ("unknown", "free", "occupied"))],
               loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    if show:
        plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--voxel", type=float, default=0.1)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    root = ROOT / "data" / "scans"
    folders = [Path(a.folder)] if a.folder else sorted(p for p in root.glob("*") if (p / "frames.npz").exists())
    if not folders or not (folders[-1] / "frames.npz").exists():
        sys.exit("스캔이 없습니다. src.sensors.auto_scan을 먼저 실행하세요.")
    folder, began = folders[-1], time.time()
    print("스캔:", folder)
    m = TsdfMap(a.voxel)
    with np.load(folder / "frames.npz") as d:
        count = len(d["poses"])
    workers = min(a.workers, count)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(integrate_part, folder, a.voxel, slice(k, None, workers)) for k in range(workers)]
        for job in jobs:
            total, weight, hits = job.result()
            m.total += total
            m.weight += weight
            m.hits += hits
    print(f"  스캔 {count}장 누적", flush=True)
    tsdf, weight, state = m.result()
    np.savez_compressed(folder / "tsdf_map.npz", tsdf=tsdf, weight=weight, state=state,
                        origin=m.low, voxel=m.voxel)
    write_ply(folder / "occupied.ply", (np.argwhere(state == OCCUPIED) + 0.5) * m.voxel + m.low)
    print(f"복셀 {a.voxel} m, 격자 {state.shape}: 막힘 {(state == OCCUPIED).sum():,}  "
          f"빈 공간 {(state == FREE).sum():,}  미확인 {(state == UNKNOWN).sum():,}  ({time.time() - began:.0f}초)")
    draw(folder / "tsdf_map.png", state, m.low, m.voxel, a.show)


if __name__ == "__main__":
    main()
