"""라이다와 깊이 카메라 2대(앞, 아래)를 한 복셀맵으로 합친다. 자세는 SLAM으로 구한 것을 쓰고, 시뮬레이터의 정답 위치는 채점에만 쓴다.

  python -m src.sensors.auto_scan 1 --dense --depth      1. 플레이 상태에서 라이다와 깊이를 함께 기록
  python -m src.mapping.fuse_depth [data/slam/폴더명]     2. SLAM -> 라이다만 / 카메라만 / 합친 지도 -> 비교

  1. 라이다, 아래 카메라로 잰 고도, CAD로 스캔마다 자세를 구한다 (icp.py)
  2. 깊이 영상을 찍은 시각의 자세를 앞뒤 스캔에서 이어 구하고, 카메라가 달린 위치를 더해 점으로 바꾼다
  3. 라이다 점과 카메라 점을 같은 TSDF에 쌓는다 (voxel_map.py). TSDF는 합이라 따로 쌓아 더해도 결과가 같다
깊이에는 D455의 거리 잡음을 넣는다: 표준편차 = 거리^2 x 시차 오차 / (초점 거리 x 렌즈 간격)
결과: data/scans/<폴더명>_fused/ 에 지도, results/fusion/<폴더명>/ 에 표와 그림
"""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
from src.localization.icp import run, score
from src.mapping.voxel_map import OCCUPIED, TsdfMap, draw, write_ply
from src.planning.cad import FIRST, PITCH, surface_points
from src.sensors.depth import FAR, NEAR

ROOT = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 848, 480                                 # 잡음은 실제 D455가 848x480으로 잴 때의 값으로 넣는다
FOCAL = WIDTH / 2 / np.tan(np.radians(87 / 2))           # 픽셀
BASE, DISPARITY = 0.095, 0.08                            # D455 렌즈 간격 (m), 시차 오차 (픽셀, 가정)
EVERY = 0.3                                              # 라이다는 이만큼 움직일 때마다 한 장 (slam_map.py와 같다)
LIDAR = np.array([0.0, 0.0, -0.3])                       # 드론에 달린 위치 (앞, 오른쪽, 아래 m). settings.py와 같다
MOUNT = {"front": (np.array([0.3, 0.0, 0.0]), np.eye(3)),
         "down": (np.array([0.0, 0.0, 0.1]), np.array([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]]))}


def between(poses, stamps, t):
    """시각 t의 자세. 앞뒤 스캔 사이를 잇는다. 기록 밖이거나 사이가 1.5초보다 길면 None."""
    k = int(np.searchsorted(stamps, t))
    if k == 0 or k == len(stamps) or stamps[k] - stamps[k - 1] > 1.5e9:
        return None
    a, b, w = poses[k - 1], poses[k], (t - stamps[k - 1]) / (stamps[k] - stamps[k - 1])
    turn = cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])[0]
    T = np.eye(4)
    T[:3, :3] = a[:3, :3] @ cv2.Rodrigues(turn * w)[0]
    T[:3, 3] = a[:3, 3] * (1 - w) + b[:3, 3] * w
    return T


def lidar_frame(name, z, rng):
    """깊이 영상 한 장 -> 라이다 좌표의 점들. D455의 잡음을 넣고, 권장 범위 밖은 버린다."""
    rows, cols = z.shape
    v, u = np.mgrid[:rows, :cols]
    ray = np.stack([np.ones(u.shape), (u - (cols - 1) / 2) * WIDTH / cols / FOCAL, (v - (rows - 1) / 2) * HEIGHT / rows / FOCAL], -1)     # 앞, 오른쪽, 아래
    z = z + rng.normal(size=z.shape) * z ** 2 * DISPARITY / (FOCAL * BASE)
    place, R = MOUNT[name]
    return (ray * z[..., None])[(z > NEAR) & (z < FAR)] @ R.T + place - LIDAR


def depth_images(source):
    """기록한 깊이 영상을 하나씩: (카메라 이름, 찍은 시각, 깊이)"""
    for file in sorted(source.glob("depth_*.npz")):
        with np.load(file) as d:
            for j, name in enumerate(MOUNT):
                yield from ((name, t, z) for z, t in zip(d[name], d["stamps"][:, j]))


def camera_rays(source, poses, stamps, rng):
    """깊이 영상 -> [(카메라 위치, 선박 좌표 점들)]"""
    rays = {name: [] for name in MOUNT}
    for name, t, z in depth_images(source):
        T, p = between(poses, stamps, t), lidar_frame(name, z, rng)
        if T is not None and len(p):
            rays[name].append((T[:3, :3] @ (MOUNT[name][0] - LIDAR) + T[:3, 3], p @ T[:3, :3].T + T[:3, 3]))
    return rays


def lidar_rays(source, poses, fits):
    rays, last = [], np.full(3, np.inf)
    with np.load(source / "frames.npz") as d:
        for i, T in enumerate(poses):
            if np.linalg.norm(T[:3, 3] - last) > EVERY and fits[i] > 0.5:
                rays.append((T[:3, 3], d[f"points_{i}"].astype(float) @ T[:3, :3].T + T[:3, 3]))
                last = T[:3, 3]
    return rays


def build(rays, low, high):
    m = TsdfMap(0.1, low, high)
    for i in range(0, len(rays), 30):
        m.integrate(rays[i:i + 30])
    return m


def near(a, b):
    """a의 점마다 b에서 가장 가까운 점까지의 거리"""
    tree = cv2.flann_Index(b.astype(np.float32), dict(algorithm=1, trees=1))
    return np.sqrt(tree.knnSearch(a.astype(np.float32), 1, params=dict(checks=64))[1][:, 0])


def truth(comps, complex_level):
    """그 구획들 안쪽에서 볼 수 있는 실제 표면의 점: 선박 구조물, 넣은 물체"""
    p, n = surface_points(3_000_000)
    x0, x1 = FIRST + PITCH * (min(comps) - 1.5), FIRST + PITCH * (max(comps) - 0.5)
    air = p + 0.05 * n                                   # 면 앞의 빈 곳이 탱크 안이면 안쪽 면이다
    inside = lambda q: (q[:, 0] > x0) & (q[:, 0] < x1) & (np.abs(q[:, 1]) < 5) & (q[:, 2] > 0) & (q[:, 2] < 10)
    ship, things = p[inside(air)], np.zeros((0, 3))
    if complex_level:
        from src.simulator.complex_tank import load, surface
        things = np.concatenate([surface(i) for i in load() if i[0] in comps])
        things = things[inside(things)]
    return ship, things


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--plain", action="store_true", help="복잡한 탱크가 아닌 맵에서 기록한 것")
    a = ap.parse_args()
    folders = [Path(a.folder)] if a.folder else sorted({p.parent for p in (ROOT / "data" / "slam").glob("*/depth_*.npz")})
    if not folders:
        sys.exit("깊이 기록이 없습니다. python -m src.sensors.auto_scan 1 --dense --depth를 먼저 실행하세요.")
    source = folders[-1].resolve()
    with np.load(source / "frames.npz") as d:
        true, stamps, comps, true_speeds = d["poses"], d["stamps"], sorted(set(d["compartment"].tolist())), d["velocity"]
    poses, speeds, fits, ms = run(source, "cad", None)
    lines = [score("SLAM", poses, speeds, true, true_speeds, ms)[1], ""]
    low = np.array([FIRST + PITCH * (min(comps) - 1.5) - 0.4, -5.4, -0.4])
    high = np.array([FIRST + PITCH * (max(comps) - 0.5) + 0.4, 5.4, 10.4])
    cameras = camera_rays(source, poses, stamps, np.random.default_rng(0))
    groups = {"lidar": lidar_rays(source, poses, fits), **cameras}
    ship, things = truth(comps, not a.plain)
    solid = np.concatenate([surface_points(3_000_000)[0], things])
    solid = solid[np.all((solid > low - 0.5) & (solid < high + 0.5), axis=1)]
    exact = camera_rays(source, true, stamps, np.random.default_rng(0))      # 카메라 위치와 시야각이 맞는지 정답 자세로 확인
    for name, rays in exact.items():
        p = np.concatenate([q for _, q in rays])[::20]
        lines.append(f"{name} 카메라 점에서 실제 표면까지 (정답 자세): 가운뎃값 {np.median(near(p, solid)) * 100:.1f} cm")
    maps = {name: build(rays, low, high) for name, rays in groups.items()}
    results, out = ROOT / "results" / "fusion" / source.name, ROOT / "data" / "scans" / (source.name + "_fused")
    results.mkdir(parents=True, exist_ok=True), out.mkdir(parents=True, exist_ok=True)
    lines += ["", "| 지도 | 영상/스캔 수 | 막힌 복셀 | 구조물 안쪽 면 중 나타난 비율 | 넣은 물체 표면 중 나타난 비율 | 잘못 생긴 복셀 |", "|---|---|---|---|---|---|"]
    for title, names in (("라이다만", ["lidar"]), ("앞 카메라만", ["front"]), ("아래 카메라만", ["down"]),
                         ("카메라 2대", ["front", "down"]), ("**라이다 + 카메라 2대**", ["lidar", "front", "down"])):
        m = TsdfMap(0.1, low, high)
        for name in names:
            m.total += maps[name].total
            m.weight += maps[name].weight
            m.hits += maps[name].hits
        tsdf, weight, state = m.result()
        cells = low + (np.argwhere(state == OCCUPIED) + 0.5) * 0.1
        seen = [f"{(near(p, cells) < 0.15).mean() * 100:.1f}%" if len(p) else "-" for p in (ship[::5], things)]
        lines.append(f"| {title} | {sum(len(groups[k]) for k in names)} | {len(cells):,} | {seen[0]} | {seen[1]} | {(near(cells, solid) > 0.2).mean() * 100:.2f}% |")
    np.savez_compressed(out / "tsdf_map.npz", tsdf=tsdf, weight=weight, state=state, origin=low, voxel=0.1)
    write_ply(out / "occupied.ply", cells)
    draw(results / "fused_map.png", state, low, 0.1, False)
    (results / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), "\n지도:", out, "\n결과:", results)


if __name__ == "__main__":
    main()
