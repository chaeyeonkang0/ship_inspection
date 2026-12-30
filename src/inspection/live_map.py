"""날고 있는 드론을 전체 선박 지도 위에 실시간으로 보여 준다. 비행 프로그램과 따로, 새 명령 프롬프트에서 실행한다.

  python -m src.inspection.live_map                                   드론 위치와 지나온 길
  python -m src.inspection.live_map 지점1.csv 지점2.csv               드론마다 갈 지점과 순서도 함께

위는 위에서 본 그림, 아래는 옆에서 본 그림이다. 위치를 읽기만 하고 드론에 명령은 보내지 않는다. 창을 닫으면 끝난다.
"""
import os
import sys
import airsim
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from src.allocation.visits import read_points
from src.planning.cad import LOW, VOXEL, CadMap
from src.sensors.scanner import FLIP, SHIP

COLORS = ("#2a6fdb", "#e07b1a")


def main():
    c = airsim.MultirotorClient(port=int(os.environ.get("AIRSIM_PORT", 41451)), timeout_value=20)
    names, ship = sorted(c.listVehicles())[:2], c.simGetObjectPose(SHIP).position.to_numpy_array()
    points, cad = [read_points(f) for f in sys.argv[1:3]], CadMap()
    solid = cad.occupied
    del cad.points, cad.normals
    fig, axes = plt.subplots(2, 1, figsize=(17, 6.5), num="Live map")
    lines, dots = [], []
    for ax, b, name, cut in ((axes[0], 1, "y (m)", 5.0), (axes[1], 2, "z (m)", 0.0)):
        flat = np.take(solid, cad.index([0, cut, cut])[3 - b], axis=3 - b)
        ax.imshow(flat.T, origin="lower", cmap="Greys", vmax=2, interpolation="nearest",
                  extent=(LOW[0], LOW[0] + flat.shape[0] * VOXEL, LOW[b], LOW[b] + flat.shape[1] * VOXEL))
        for part, color in zip(points, COLORS):
            for i, (_, p) in enumerate(part):
                ax.plot(p[0], p[b], "o", mfc="none", color=color, ms=8)
                ax.annotate(str(i + 1), (p[0], p[b]), xytext=(5, 5), textcoords="offset points", fontsize=8, color=color)
        lines.append([ax.plot([], [], color=color, lw=1.6)[0] for color in COLORS])
        dots.append([ax.plot([], [], "o", color=color, ms=11, mec="black", label=name_)[0] for color, name_ in zip(COLORS, names)])
        ax.set(xlabel="x (m)", ylabel=name, aspect="equal")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Top view"), axes[1].set_title("Side view")
    fig.tight_layout()
    trails = [[] for _ in names]
    while plt.fignum_exists(fig.number):
        try:
            now = [(c.simGetObjectPose(n).position.to_numpy_array() - ship) * FLIP for n in names]
        except Exception:                                # 언리얼이 꺼졌다. 마지막 그림은 남겨 둔다
            print("언리얼과 연결이 끊겼습니다. 창을 닫으면 끝납니다.")
            return plt.show()
        for k, p in enumerate(now):
            if trails[k] and np.linalg.norm(p - trails[k][-1]) > 8:
                trails[k].append(np.full(3, np.nan))     # 순간이동한 곳은 잇지 않는다
            trails[k].append(p)
            q = np.array(trails[k])
            for row, b in ((0, 1), (1, 2)):
                lines[row][k].set_data(q[:, 0], q[:, b])
                dots[row][k].set_data([p[0]], [p[b]])
        plt.pause(0.25)


if __name__ == "__main__":
    main()
