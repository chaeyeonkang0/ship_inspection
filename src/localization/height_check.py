"""아래 D455의 깊이로 잰 높이의 오차를 잰다: 그대로 쓸 때와, 기압계로 튀는 값을 잡을 때. 언리얼 없이 저장된 기록을 쓴다.

  python -m src.localization.height_check [data/slam/폴더명]      auto_scan --dense --depth 기록을 쓴다

결과: results/fusion/<폴더명>/height.md, height.png
"""
import sys
from pathlib import Path
import numpy as np
from src.mapping.fuse_depth import BASE, DISPARITY, FOCAL, LIDAR, between, depth_images
from src.sensors.depth import UNDER, Level, below

ROOT = Path(__file__).resolve().parents[2]


def main():
    folders = [Path(sys.argv[1])] if len(sys.argv) > 1 else sorted({p.parent for p in (ROOT / "data" / "slam").glob("*/depth_*.npz")})
    if not folders:
        sys.exit("깊이 기록이 없습니다. python -m src.sensors.auto_scan 1 --dense --depth를 먼저 실행하세요.")
    source, rng, rows, level = folders[-1].resolve(), np.random.default_rng(0), [], Level()
    with np.load(source / "frames.npz") as d:
        poses, stamps, baro = d["poses"], d["stamps"], d["barometer"]
    tall = lambda T: (T @ np.r_[-LIDAR, 1])[2]           # 드론 중심의 실제 높이
    for name, t, z in depth_images(source):
        T = between(poses, stamps, t) if name == "down" else None
        if T is None:
            continue
        z = z + rng.normal(size=z.shape) * z ** 2 * DISPARITY / (FOCAL * BASE)
        rows.append((t, tall(T), below(z) + UNDER, level.update(below(z), np.interp(t, stamps, baro))))
    r = np.array(rows)
    lines = [f"아래 카메라 영상 {len(r)}장", "", "| 방법 | 보통 오차 (가운뎃값) | RMSE | 최대 | 0.3 m 넘게 틀린 횟수 |", "|---|---|---|---|---|"]
    for title, m in zip(("아래 D455 그대로", "**아래 D455 + 기압계로 튀는 값 잡기**"), r[:, 2:].T):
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
    for m, style, name in zip(r[:, 2:].T, ("b.", "r-"), ("down D455", "corrected")):
        ax.plot(x, m, style, label=name, lw=1)
    ax.set(xlabel="time (s)", ylabel="height (m)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out / "height.png", dpi=120)
    print("\n".join(lines), "\n결과:", out)


if __name__ == "__main__":
    main()
