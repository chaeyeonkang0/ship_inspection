"""아래 D455의 깊이로 잰 높이의 오차를 잰다: 그대로 쓸 때와, IMU의 상하 움직임으로 튀는 값을 잡을 때. 언리얼 없이 저장된 기록을 쓴다.

  python -m src.localization.height_check [data/slam/폴더명]      auto_scan --dense --depth 기록을 쓴다

결과: results/fusion/<폴더명>/height.md, height.png
"""
import sys
from pathlib import Path
import numpy as np
from src.mapping.fuse_depth import BASE, DISPARITY, FOCAL, LIDAR, between
from src.sensors.depth import UNDER, Level

ROOT = Path(__file__).resolve().parents[2]


def main():
    folders = [Path(sys.argv[1])] if len(sys.argv) > 1 else sorted({p.parent for p in (ROOT / "data" / "slam").glob("*/depth_*.npz")})
    if not folders:
        sys.exit("깊이 기록이 없습니다. python -m src.sensors.auto_scan 1 --dense --depth를 먼저 실행하세요.")
    source, rows, level = folders[-1].resolve(), [], Level()
    with np.load(source / "frames.npz") as d:
        poses, stamps = d["poses"], d["stamps"]
    parts = {k: [] for k in ("level_stamps", "level", "spots", "imu_stamps", "imu")}
    for file in sorted(source.glob("depth_*.npz")):
        with np.load(file) as d:
            if "imu" not in d.files:
                sys.exit("IMU가 없는 예전 기록입니다. auto_scan 1 --dense --depth로 다시 기록하세요.")
            for k in parts:
                parts[k].append(d[k if k in d.files else "level"])         # 예전 기록의 level은 다섯 곳으로 잰 값이다
    parts = {k: np.concatenate(v) for k, v in parts.items()}
    rng, k = np.random.default_rng(0), 0                 # D455의 잡음: 다섯 곳의 가운뎃값이라 한 픽셀보다 작다
    noise = lambda z: z + rng.normal() * z ** 2 * DISPARITY / (FOCAL * BASE) / 3
    for t, distance, spots in zip(parts["level_stamps"], parts["level"], parts["spots"]):
        while k < len(parts["imu_stamps"]) and parts["imu_stamps"][k] <= t:
            level.imu(parts["imu_stamps"][k], parts["imu"][k, :3], parts["imu"][k, 3:])
            k += 1
        distance = noise(distance)
        level.camera(t, distance)
        T = between(poses, stamps, t)
        if T is not None:
            rows.append((t, (T @ np.r_[-LIDAR, 1])[2], noise(spots) + UNDER, distance + UNDER, level.height))
    r = np.array(rows)
    lines = [f"고도용 카메라 영상 {len(r)}장", "", "| 방법 | 보통 오차 (가운뎃값) | RMSE | 최대 | 0.3 m 넘게 틀린 횟수 |", "|---|---|---|---|---|"]
    for title, m in zip(("다섯 곳의 가운뎃값 (논문)", "가장 깊은 면", "**가장 깊은 면 + IMU**"), r[:, 2:].T):
        e = np.abs(m - r[:, 1])
        lines.append(f"| {title} | {np.median(e) * 100:.1f} cm | {np.sqrt((e ** 2).mean()) * 100:.1f} cm | {e.max() * 100:.0f} cm | {(e > 0.3).sum()} |")
    out = ROOT / "results" / "fusion" / source.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "height.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    x = (r[:, 0] - r[0, 0]) / 1e9
    ax.plot(x, r[:, 1], "k-", label="true")
    for m, style, name in zip(r[:, 2:].T, ("c.", "b.", "r-"), ("five spots", "deepest plane", "deepest plane + IMU")):
        ax.plot(x, m, style, label=name, lw=1)
    ax.set(xlabel="time (s)", ylabel="height (m)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out / "height.png", dpi=120)
    print("\n".join(lines), "\n결과:", out)


if __name__ == "__main__":
    main()
