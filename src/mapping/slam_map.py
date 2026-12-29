"""촘촘한 기록에서 SLAM으로 자세를 구하고, 그 자세로 복셀맵과 메시를 만든다. 시뮬레이터의 정답 위치는 채점에만 쓴다.

  python -m src.sensors.auto_scan --dense                    1. 플레이 상태에서 기록 (data/slam)
  python -m src.mapping.slam_map [data/slam/폴더명]           2. SLAM -> 복셀맵 -> 메시 -> 채점
  python -m src.mapping.slam_map [폴더] --score              이미 만든 지도를 다시 채점만

순서는 MUSSOL-3D(4.2.1, 5절)를 따른다: 라이다 위치 추정 -> 비행 후 처리 -> TSDF -> 메시. 메시 다듬기는 refine_mesh.py가 한다.
다른 점: 논문은 설계도 없이 LiODOM으로 추정하고 만들던 메시에 ICP로 맞춰 보정한다. 여기서는 처음부터 CAD에 맞춘다.
  1. 라이다와 고도 센서로 스캔마다 자세를 구한다 (icp.py, 비행이 끝난 뒤 모든 스캔을 다시 맞춤)
  2. 0.3 m 움직일 때마다 한 장씩 골라 TSDF로 합친다 (Voxblox와 같은 방식, voxel_map.py)
  3. TSDF에서 표면을 뽑아 메시(mesh.ply)로 저장한다
  4. CAD, 그리고 레벨에 넣은 물체(complex_tank.json)의 표면이 복셀에 나타난 비율을 잰다
결과: data/scans/<폴더명>/ 에 지도, results/voxel_map/<폴더명>/ 에 표와 그림
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np
from src.localization.icp import run, score
from src.mapping.voxel_map import OCCUPIED

ROOT = Path(__file__).resolve().parents[2]
EVERY = 0.3                      # 이만큼 움직일 때마다 한 장 (m)


def estimate(source, out):
    """SLAM 자세를 구하고, 고른 스캔과 함께 voxel_map.py가 읽는 형식으로 저장한다."""
    with np.load(source / "frames.npz") as d:
        truth, stamps, comp = d["poses"], d["stamps"], d["compartment"]
        true_speeds = d["velocity"]
    poses, speeds, fits, ms = run(source, "cad", None)
    _, line = score("SLAM", poses, speeds, truth, true_speeds, ms)
    keep, last = [], np.full(3, np.inf)
    for i, T in enumerate(poses):
        if np.linalg.norm(T[:3, 3] - last) > EVERY and fits[i] > 0.5:
            keep.append(i)
            last = T[:3, 3]
    out.mkdir(parents=True, exist_ok=True)
    with np.load(source / "frames.npz") as d, zipfile.ZipFile(out / "frames.npz", "w", zipfile.ZIP_STORED) as z:
        def write(name, array):
            with z.open(name + ".npy", "w") as f:
                np.lib.format.write_array(f, np.ascontiguousarray(array))
        for k, i in enumerate(keep):
            write(f"points_{k}", d[f"points_{i}"])
        write("poses", poses[keep]), write("stamps", stamps[keep]), write("compartment", comp[keep]), write("poses_truth", truth[keep])
    return [line, f"복셀맵에 쓴 스캔 {len(keep)}장 / 전체 {len(poses)}장"]


def mesh(folder, thin=True):
    """TSDF의 0인 면을 뽑는다 (surface nets). 보이지 않은 칸과 닿은 면은 만들지 않는다.

    얇은 철판을 양쪽에서 보면 앞뒤의 거리가 평균되어 음수인 칸이 없어지고, 판이 메시에서 사라진다.
    thin이면 라이다가 맞은 칸을 표면 안쪽으로 정해 판을 남긴다. 대신 표면이 최대 반 칸쯤 두꺼워진다."""
    with np.load(folder / "tsdf_map.npz") as d:
        f, low, voxel = d["tsdf"], d["origin"], float(d["voxel"])
        if thin:
            f = np.where(d["state"] == OCCUPIED, np.minimum(f, -0.3 * voxel), f)
    corner = [f[i:f.shape[0] - 1 + i, j:f.shape[1] - 1 + j, k:f.shape[2] - 1 + k] for i, j, k in np.ndindex(2, 2, 2)]
    corner = np.stack(corner, -1)
    cell = np.isfinite(corner).all(-1) & (corner.min(-1) < 0) & (corner.max(-1) > 0)
    at, v = np.argwhere(cell), corner[cell]
    offsets, total, count = np.array(list(np.ndindex(2, 2, 2)), float), np.zeros((len(v), 3)), np.zeros(len(v))
    for a in range(8):                                   # 부호가 바뀌는 모서리들의 가운데가 꼭짓점
        for b in range(a + 1, 8):
            if np.abs(offsets[a] - offsets[b]).sum() == 1:
                cross = (v[:, a] < 0) != (v[:, b] < 0)
                t = v[cross, a] / (v[cross, a] - v[cross, b])
                total[cross] += offsets[a] + t[:, None] * (offsets[b] - offsets[a])
                count[cross] += 1
    points = low + (at + 0.5 + total / count[:, None]) * voxel
    number = np.full(cell.shape, -1)
    number[tuple(at.T)] = np.arange(len(at))
    faces = []
    for axis in range(3):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        a0 = [slice(None)] * 3
        a1 = [slice(None)] * 3
        a0[axis], a1[axis] = slice(0, -1), slice(1, None)
        s0, s1 = f[tuple(a0)], f[tuple(a1)]
        e = np.argwhere(np.isfinite(s0) & np.isfinite(s1) & ((s0 < 0) != (s1 < 0)))
        e = e[(e[:, b] > 0) & (e[:, c] > 0) & (e[:, b] < f.shape[b] - 1) & (e[:, c] < f.shape[c] - 1)]
        quad = []
        for db, dc in ((1, 1), (0, 1), (0, 0), (1, 0)):
            q = e.copy()
            q[:, b] -= db
            q[:, c] -= dc
            quad.append(number[tuple(q.T)])
        quad = np.stack(quad, 1)
        flip = s0[tuple(e.T)] > 0
        quad[flip] = quad[flip][:, ::-1]
        faces.append(quad[(quad >= 0).all(1)])
    faces = np.concatenate(faces)
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    body = np.empty(len(faces), [("n", "u1"), ("i", "<i4", 4)])
    body["n"], body["i"] = 4, faces
    (folder / "mesh.ply").write_bytes(head.encode() + points.astype("<f4").tobytes() + body.tobytes())
    return f"메시: 꼭짓점 {len(points):,}개, 면 {len(faces):,}개"


def grade(folder, complex_level):
    """실제 표면 점 근처(0.15 m)에 막힌 복셀이 있는 비율과, 반대로 실제 표면에서 먼 복셀의 비율"""
    import cv2
    from src.planning.cad import surface_points
    from src.simulator.complex_tank import load, surface
    with np.load(folder / "tsdf_map.npz") as d:
        state, low, voxel = d["state"], d["origin"], float(d["voxel"])
    cells = low + (np.argwhere(state == OCCUPIED) + 0.5) * voxel
    near = lambda a, b: np.sqrt(cv2.flann_Index(b.astype(np.float32), dict(algorithm=1, trees=1)).knnSearch(
        a.astype(np.float32), 1, params=dict(checks=64))[1][:, 0])
    ship = surface_points(1_000_000)[0]
    lines, solid = [f"막힌 복셀 {len(cells):,}개 (한 변 {voxel:g} m)"], [ship]
    lines.append(f"선박 구조물 표면이 복셀에 나타난 비율 {(near(ship[::10], cells) < 0.15).mean() * 100:.1f}% (바깥 면 포함)")
    if complex_level:
        items, found = load(), {}
        parts = [surface(i) for i in items]
        solid += parts
        for i, p in zip(items, parts):
            found.setdefault(i[1], []).append((near(p, cells) < 0.15).mean())
        lines += ["", "| 넣은 물체 | 개수 | 표면이 복셀에 나타난 비율 (평균) | 절반 넘게 나타난 개수 |", "|---|---|---|---|"]
        for name, r in sorted(found.items(), key=lambda x: np.mean(x[1])):
            lines.append(f"| {name} | {len(r)} | {np.mean(r) * 100:.0f}% | {(np.array(r) > 0.5).sum()} |")
        every = np.concatenate([np.array(r) for r in found.values()])
        lines += [f"| **전체** | {len(every)} | {every.mean() * 100:.0f}% | {(every > 0.5).sum()} |", ""]
    far = near(cells, np.concatenate(solid)) > 0.2
    lines.append(f"실제 표면에서 0.2 m 넘게 떨어진 복셀 (잘못 생긴 것) {far.mean() * 100:.2f}%")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--plain", action="store_true", help="복잡한 탱크가 아닌 맵에서 기록한 것")
    a = ap.parse_args()
    folders = [Path(a.folder)] if a.folder else sorted(p.parent for p in (ROOT / "data" / "slam").glob("*/frames.npz"))
    if not folders:
        sys.exit("기록이 없습니다. python -m src.sensors.auto_scan --dense를 먼저 실행하세요.")
    source = folders[-1].resolve()
    out, results = ROOT / "data" / "scans" / source.name, ROOT / "results" / "voxel_map" / source.name
    results.mkdir(parents=True, exist_ok=True)
    lines = []
    if not a.score:
        lines = estimate(source, out)
        subprocess.run([sys.executable, "-m", "src.mapping.voxel_map", str(out), "--workers", str(a.workers)], cwd=ROOT, check=True)
        lines.append(mesh(out))
    lines += grade(out, not a.plain)
    (results / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (results / "tsdf_map.png").write_bytes((out / "tsdf_map.png").read_bytes())
    print("\n".join(lines), "\n지도:", out, "\n결과:", results)


if __name__ == "__main__":
    main()
