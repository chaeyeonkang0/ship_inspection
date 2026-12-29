"""slam_map이 만든 메시를 MUSSOL-3D(5절)와 같은 순서로 다듬고, 실제 표면과의 거리를 잰다.

  pip install --no-deps --target data/mesh_lib pymeshlab       한 번만 (다른 패키지는 바꾸지 않는다)
  python -m src.mapping.refine_mesh [data/scans/폴더명] [--plain]

1. 면이 200개보다 적은 떨어진 조각 지우기   2. 모서리 100개보다 적은 구멍 메우기   3. 매끄럽게 하고 색 입히기
논문처럼 거리의 평균과 표준편차를 재되, 기준은 측량기 점군이 아니라 CAD와 레벨에 넣은 물체의 표면이다.
탱크의 큰 구멍은 드론이 지나는 통로다. 통로 둘레가 100모서리보다 짧으면 막히므로, 메운 뒤에도 뚫려 있는지 확인한다.
결과: data/scans/<폴더명>/mesh_refined.ply, results/voxel_map/<폴더명>/mesh.md, mesh.png
"""
import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "data" / "mesh_lib"))
SMALL, HOLE = 200, 100
LIMITS = (0.5, 1.0, 3.0, 5.0)            # 이보다 먼 점은 짝이 없는 것으로 보고 뺀다 (논문의 표 5와 같은 값)


def refine(path, out):
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(path))
    before = ms.current_mesh().face_number()
    ms.meshing_remove_connected_component_by_face_number(mincomponentsize=SMALL)
    left = ms.current_mesh().face_number()
    ms.meshing_repair_non_manifold_edges()               # 구멍 메우기는 모서리마다 면이 둘 이하여야 한다
    ms.meshing_close_holes(maxholesize=HOLE)
    closed = ms.current_mesh().face_number()
    ms.apply_coord_taubin_smoothing()                    # 줄어들지 않는 매끄럽게 하기
    ms.compute_color_by_function_per_vertex(x="60+z*18", y="130", z="235-z*18", a="255")
    ms.compute_normal_per_vertex()
    ms.save_current_mesh(str(out))
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix(), (before, left, closed)


def sample(v, f, count, seed=0):
    """면적에 비례해 표면 점을 뽑는다. 반환: 점, 법선"""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    rng = np.random.default_rng(seed)
    k = rng.choice(len(f), count, p=area / area.sum())
    r = np.sqrt(rng.random(count))[:, None]
    s = rng.random(count)[:, None]
    return (1 - r) * a[k] + r * (1 - s) * b[k] + r * s * c[k], n[k] / np.maximum(area[k], 1e-12)[:, None]


def compare(points, solid):
    import cv2
    tree = cv2.flann_Index(solid.astype(np.float32), dict(algorithm=1, trees=1))
    d = np.sqrt(tree.knnSearch(points.astype(np.float32), 1, params=dict(checks=64))[1][:, 0])
    return [(t, d[d < t].mean(), d[d < t].std(), (d >= t).mean()) for t in LIMITS]


def picture(path, v, f, spans):
    """앞쪽 벽(y가 작은 쪽)과 천장을 떼고 비스듬히 내려다본 그림"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p, n = sample(v, f, 14_000_000)
    keep = (p[:, 1] > -4.9) & (p[:, 2] < 9.8)
    p, n = p[keep], n[keep]
    look = np.array([0.35, 0.80, -0.48])
    look /= np.linalg.norm(look)
    right = np.cross(look, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    light = np.array([-0.3, -0.75, 0.6])
    shade = 0.35 + 0.65 * np.abs(n @ (light / np.linalg.norm(light)))
    color = plt.cm.viridis(np.clip(p[:, 2] / 10, 0, 1))[:, :3] * shade[:, None]
    fig, axes = plt.subplots(len(spans), 1, figsize=(14, 5.2 * len(spans)), constrained_layout=True)
    for ax, (title, x0, x1, size) in zip(np.atleast_1d(axes), spans):
        k = (p[:, 0] > x0) & (p[:, 0] < x1)
        a, b, far, c = p[k] @ right, p[k] @ up, p[k] @ look, color[k]
        i, j = ((a - a.min()) / size).astype(int), ((b - b.min()) / size).astype(int)
        image = np.ones((j.max() + 1, i.max() + 1, 3))
        order = np.argsort(-far)                          # 먼 것부터 칠한다
        image[j[order], i[order]] = c[order]
        ax.imshow(image, origin="lower", interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--plain", action="store_true", help="복잡한 탱크가 아닌 맵에서 기록한 것")
    a = ap.parse_args()
    from src.planning.cad import surface_points
    from src.simulator.complex_tank import load, surface
    folder = Path(a.folder) if a.folder else sorted(p.parent for p in (ROOT / "data" / "scans").glob("*/mesh.ply"))[-1]
    folder = folder.resolve()
    results = ROOT / "results" / "voxel_map" / folder.name
    results.mkdir(parents=True, exist_ok=True)
    v, f, (before, left, closed) = refine(folder / "mesh.ply", folder / "mesh_refined.ply")
    solid = np.concatenate([surface_points(1_000_000)[0], *([] if a.plain else [surface(i) for i in load()])])
    p = sample(v, f, 200_000)[0]
    lines = [f"면 {before:,}개 -> 작은 조각을 지운 뒤 {left:,}개 -> 구멍을 메운 뒤 {closed:,}개", "",
             "| 이보다 먼 점은 제외 | 평균 거리 | 표준편차 | 제외한 점 |", "|---|---|---|---|"]
    lines += [f"| {t:g} m | {m * 100:.1f} cm | {s * 100:.1f} cm | {o * 100:.2f}% |" for t, m, s, o in compare(p, solid)]
    if not a.plain:                                      # 물체마다 표면이 메시에 나타난 비율
        import cv2
        dense = sample(v, f, 3_000_000, 1)[0]
        tree, found = cv2.flann_Index(dense.astype(np.float32), dict(algorithm=1, trees=1)), {}
        for i in load():
            d = np.sqrt(tree.knnSearch(surface(i).astype(np.float32), 1, params=dict(checks=64))[1][:, 0])
            found.setdefault(i[1], []).append((d < 0.15).mean())
        every = np.concatenate(list(found.values()))
        lines += ["", "| 넣은 물체 | 메시에 나타난 비율 (평균) | 절반 넘게 나타난 개수 |", "|---|---|---|"]
        lines += [f"| {k} | {np.mean(r) * 100:.0f}% | {(np.array(r) > 0.5).sum()} / {len(r)} |" for k, r in sorted(found.items(), key=lambda x: np.mean(x[1]))]
        lines += [f"| **전체** | {every.mean() * 100:.0f}% | {(every > 0.5).sum()} / {len(every)} |"]
    walls = [5.15 + 10.1 * k for k in range(7)]
    shut = [k + 1 for k, x in enumerate(walls)
            if ((np.abs(p[:, 0] - x) < 0.3) & (np.abs(p[:, 1]) < 0.5) & (np.abs(p[:, 2] - 5) < 0.6)).sum() > 3]
    lines += ["", f"통로 7곳 가운데 막힌 곳: {shut or '없음'}"]
    (results / "mesh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    picture(results / "mesh.png", v, f, [("Compartments 1 to 8", -5.3, 76.2, 0.06), ("Compartments 2 and 3", 5.0, 25.5, 0.035)])
    print("\n".join(lines), "\n결과:", results)


if __name__ == "__main__":
    main()
