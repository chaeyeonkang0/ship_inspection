"""복셀맵을 입체로 그린다. 천장과 앞쪽 벽을 걷어내 안쪽이 보이게 하고, 원본 모델과 비교한다.

  python -m src.mapping.voxel_view [data/scans/폴더명]     결과: 스캔 폴더의 voxel_view.png
"""
import sys
from pathlib import Path
import numpy as np
from src.mapping.distance_map import latest_map

ROOT = Path(__file__).resolve().parents[2]

OCCUPIED = 2
STL = ROOT / "model" / "8_comp_longs_v2.stl"
CUT_Y, CUT_Z = -3.6, 9.55                        # 이보다 앞(-y)과 위는 그리지 않는다
YAW, PITCH = np.radians(28), np.radians(33)      # 보는 방향
FORWARD = np.array([np.sin(YAW) * np.cos(PITCH), np.cos(YAW) * np.cos(PITCH), -np.sin(PITCH)])
RIGHT = np.array([np.cos(YAW), -np.sin(YAW), 0.0])
UP = np.cross(RIGHT, FORWARD)
LIGHT = np.array([0.80, 0.62, 1.0])              # x, y, z 방향 면의 밝기


def render(points, axis, pixel):
    """점들을 화면에 투영하고 가까운 것만 남긴다."""
    keep = (points[:, 1] > CUT_Y) & (points[:, 2] < CUT_Z)
    points, axis = points[keep], axis[keep]
    u, v, depth = points @ RIGHT, points @ UP, points @ FORWARD
    box = np.array([[x, y, z] for x in (-5.2, 76.1) for y in (-5.2, 5.2) for z in (-0.2, 10.2)])
    u0, v1 = (box @ RIGHT).min(), (box @ UP).max()
    w = int(((box @ RIGHT).max() - u0) / pixel) + 2
    h = int((v1 - (box @ UP).min()) / pixel) + 2
    cell = ((v1 - v) / pixel).astype(int) * w + ((u - u0) / pixel).astype(int)
    order = np.argsort(-depth)                   # 먼 것부터 칠한다
    image, far = np.full(h * w, np.nan), np.full(h * w, np.nan)
    image[cell[order]], far[cell[order]] = LIGHT[axis[order]], depth[order]
    far = far.reshape(h, w)
    edge = np.zeros((h, w), bool)
    edge[1:] |= np.abs(np.diff(far, axis=0)) > 0.35
    edge[:, 1:] |= np.abs(np.diff(far, axis=1)) > 0.35
    image = image.reshape(h, w)
    image[edge] *= 0.45
    return image


def voxel_points(occupied, low, size, pixel):
    """보이는 쪽 면(-x, -y, +z)마다 점을 촘촘히 찍는다."""
    n = int(np.ceil(size / pixel * 1.3))
    g = (np.arange(n) + 0.5) / n
    a, b = (m.ravel() for m in np.meshgrid(g, g))
    pad, points, axes = np.pad(occupied, 1), [], []
    for axis, side in ((0, -1), (1, -1), (2, 1)):
        shown = occupied & ~np.roll(pad, -side, axis)[1:-1, 1:-1, 1:-1]
        face = np.empty((len(a), 3))
        face[:, axis] = side > 0
        face[:, (axis + 1) % 3], face[:, (axis + 2) % 3] = a, b
        p = ((np.argwhere(shown)[:, None] + face) * size + low).reshape(-1, 3)
        points.append(p)
        axes.append(np.full(len(p), axis))
    return np.concatenate(points), np.concatenate(axes)


def model_points(count=12_000_000):
    raw = STL.read_bytes()
    t = np.frombuffer(raw[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"].astype(float)
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(normal, axis=1)
    rng = np.random.default_rng(0)
    i = rng.choice(len(t), count, p=area / area.sum())
    r, s = np.sqrt(rng.random((count, 1))), rng.random((count, 1))
    return t[i, 0] * (1 - r) + t[i, 1] * r * (1 - s) + t[i, 2] * r * s, np.abs(normal[i]).argmax(1)


def coarse(occupied, k):
    """k x k x k 칸을 하나로 합친다 (하나라도 막혔으면 막힘)."""
    shape = [int(np.ceil(s / k)) for s in occupied.shape]
    big = np.zeros([s * k for s in shape], bool)
    big[tuple(slice(0, s) for s in occupied.shape)] = occupied
    return big.reshape(shape[0], k, shape[1], k, shape[2], k).any(axis=(1, 3, 5))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = Path(sys.argv[1]) / "tsdf_map.npz" if len(sys.argv) > 1 else latest_map()
    with np.load(path) as d:
        occupied, low, voxel = d["state"] == OCCUPIED, d["origin"], float(d["voxel"])
    pixel = 0.05
    images = [("Original model", render(*model_points(), pixel))]
    for k in (1, 2, 3):
        images.append((f"Voxel map, {k * voxel:.1f} m",
                       render(*voxel_points(coarse(occupied, k), low, k * voxel, pixel), pixel)))
    fig, axes = plt.subplots(2, 2, figsize=(18, 10.5))
    for ax, (title, image) in zip(axes.ravel(), images):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1.08, interpolation="nearest")
        ax.set_title(title, fontsize=14)
        ax.axis("off")
    fig.suptitle("8-compartment tank, roof and near wall removed", fontsize=15)
    fig.tight_layout()
    fig.savefig(path.with_name("voxel_view.png"), dpi=90)
    print("그림 저장:", path.with_name("voxel_view.png"))


if __name__ == "__main__":
    main()
