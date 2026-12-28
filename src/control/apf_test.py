"""복셀맵에서 읽은 거리로 격벽 앞에 멈추는 실험. NTNU_BallastTank 맵에서 플레이를 누른 뒤 실행.

  python -m src.control.apf_test                 다섯 방법 x 0.5, 1, 2 m/s 전부 (약 5분)
  python -m src.control.apf_test combined 2.0    하나만          python -m src.control.apf_test 2.0   그 속도의 다섯 방법
  python -m src.control.apf_test plot            모은 결과를 표와 그림으로
  --map data/scans/폴더명   격벽 실험에 쓸 복셀맵 (기본은 가장 최근). 배관을 넣고 스캔한 지도는 기둥이 가까워 맞지 않는다.
  --obstacle 을 붙이면 격벽 대신 지도에 없는 기둥으로 실험한다. 거리는 실시간 라이다로 잰다.

조종사가 격벽 쪽으로 계속 미는 상황이다. 드론은 복셀맵의 거리만 보고 1 m 앞에서 멈춰야 한다.
실제 거리(true)는 원본 모델의 격벽 위치로 계산하며 채점에만 쓴다. 위치와 속도는 시뮬레이터 참값이다.
"""
import sys
import time
from pathlib import Path
import airsim
import numpy as np
from src.control import apf
from src.control.avoid import nearest_faces, safe_velocity
from src.mapping.distance_map import DistanceMap, latest_map
from src.simulator.obstacles import remove, spawn
from src.sensors.scanner import FLIP, NAME, Scanner, check_map, state

ROOT = Path(__file__).resolve().parents[2]

WALL_X = 5.1                               # 1번 격벽의 실제 앞면 (채점용)
HEIGHT = 3.0                               # 통로(4~6 m)보다 낮아 앞이 막힌 높이
START = {0.5: 3.5, 1.0: 5.0, 2.0: 8.0}     # 속도별 출발 거리 (m)
OBSTACLE = "--obstacle" in sys.argv
MAP = sys.argv[sys.argv.index("--map") + 1] if "--map" in sys.argv[:-1] else None
PILLAR = np.array([4.0, 0.0])              # 기둥 중심 (선박 좌표), 지름은 아래
PILLAR_D = 0.6
if OBSTACLE:
    START = {0.5: 3.5, 1.0: 5.0, 2.0: 7.2}
FRONT = PILLAR[0] - PILLAR_D / 2 if OBSTACLE else WALL_X      # 막는 물체의 앞면 x
METHODS = [*apf.METHODS, "multi"]
RESULTS = ROOT / "results" / ("obstacle_test" if OBSTACLE else "apf_test")
COLORS = {"distance": "#257de0", "damping": "#00b894", "velocity": "#f47230", "combined": "#7b3fb5", "multi": "#191919"}


class LiveLidar:
    """실시간 라이다에서 장애물 면을 찾는다. DistanceMap과 같은 방법으로 쓴다."""

    def __init__(self, scanner):
        self.s, self.world = scanner, np.zeros((0, 3))

    def update(self, p):
        scan = self.s.read()
        if scan:
            self.world = scan[1] @ scan[2][:3, :3].T + scan[2][:3, 3]
        self.faces = nearest_faces(self.world - p)

    def distance(self, p):
        return min((d for d, _ in self.faces), default=9.0)

    def toward(self, p):
        return min(self.faces, key=lambda f: f[0])[1] if self.faces else np.array([1.0, 0.0])


def true_distance(p):
    return np.linalg.norm(p[:2] - PILLAR) - PILLAR_D / 2 if OBSTACLE else WALL_X - p[0]


def ready(c):
    """이륙해서 1번 구획 가운데로 간다."""
    c.enableApiControl(True, NAME)
    c.armDisarm(True, NAME)
    if c.getMultirotorState(NAME).landed_state == airsim.LandedState.Landed:
        c.takeoffAsync(vehicle_name=NAME).join()
    s = Scanner(c)
    x, y, _ = s.position()
    for goal in ((x, y, 5.0), (x, 0, 5.0), (0.1, 0, 5.0)):
        s.go(goal, record=False, tol=0.15)
    return s


def approach(s, field, method, speed):
    """기록: 시간, 실제 거리, 지도 거리, 앞으로 가는 속도, 명령, 충돌 여부"""
    log, start = [], None
    want = np.array([speed, 0.0])
    while True:
        k = s.c.getMultirotorState(NAME)
        start = start or k.timestamp
        t = (k.timestamp - start) / 1e9
        p, v = state(s.c)
        p, v = s.to_ship(p), v * FLIP
        true = true_distance(p)
        if OBSTACLE:
            field.update(p)
        d, n = field.distance(p), field.toward(p)
        if method == "multi":
            faces = field.faces if OBSTACLE else [(d, n)]
            cmd = safe_velocity(want, v[:2], faces, apf.D_STOP)
        else:
            want_app = max(want @ n, 0.0)
            app = apf.METHODS[method](d, v[:2] @ n, want_app)
            if want_app == 0:
                app = min(app, 0.0) if d < apf.D_STOP else 0.0     # 앞이 아닌 벽은 가까울 때만 밀어낸다
            cmd = want + (app - want_app) * n                      # 장애물 쪽 성분만 바꾼다
        cmd = np.clip([cmd[0], cmd[1] - p[1], HEIGHT - p[2]], -3, 3)
        hit = s.c.simGetCollisionInfo(NAME).time_stamp != s.hit_time
        log.append((t, true, d, v[0], cmd[0], hit))
        if hit or t > START[speed] / speed + 5:
            s.c.hoverAsync(vehicle_name=NAME)
            return np.array(log)
        s.c.moveByVelocityAsync(*map(float, cmd * FLIP), 0.5, vehicle_name=NAME)
        time.sleep(0.03)


def report(name, speed, log):
    end = log[:, 0] > log[-1, 0] - 1.5
    hit = log[:, 5].any()
    stop = "    -" if hit else f"{log[end, 1].mean():5.2f}"
    print(f"{name:9s} {speed:3.1f} m/s   최소 {log[:, 1].min():5.2f} m   정지 {stop} m   {'충돌' if hit else ''}", flush=True)


def fly(cases):
    if not OBSTACLE:
        path = Path(MAP) / "tsdf_map.npz" if MAP else latest_map()
        print("복셀맵:", path)
        field = DistanceMap(path, HEIGHT)
    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    check_map(c)
    RESULTS.mkdir(parents=True, exist_ok=True)
    s = ready(c)
    if OBSTACLE:
        spawn(c, [("pillar", (*PILLAR, 4.96), PILLAR_D, 9.9, "z")])
        time.sleep(1)
    try:
        for name, speed in cases:
            s.go((FRONT - START[speed], 0, HEIGHT), record=False, tol=0.1)
            if OBSTACLE:
                field = LiveLidar(s)
            log = approach(s, field, name, speed)
            np.savetxt(RESULTS / f"{name}_{speed:.1f}.csv", log, delimiter=",", fmt="%.4f", comments="",
                       header="time_s,true_distance_m,map_distance_m,speed_mps,command_mps,collision")
            report(name, speed, log)
            time.sleep(0.5)
            if log[:, 5].any():                                # 부딪혔으면 처음 상태로 되돌린다
                c.reset()
                time.sleep(1)
                s = ready(c)
    finally:
        c.landAsync(timeout_sec=30, vehicle_name=NAME).join()
        c.armDisarm(False, NAME)
        c.enableApiControl(False, NAME)
        if OBSTACLE:
            remove(c)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logs = {}
    for f in RESULTS.glob("*.csv"):
        name, speed = f.stem.split("_")
        logs[float(speed), name] = np.loadtxt(f, delimiter=",", skiprows=1)
    if not logs:
        sys.exit("저장된 실험이 없습니다.")
    speeds = sorted({k[0] for k in logs})
    fig, axes = plt.subplots(1, len(speeds), figsize=(4.6 * len(speeds), 4.2), sharey=True, squeeze=False)
    for ax, speed in zip(axes[0], speeds):
        for name, color in COLORS.items():
            if (speed, name) in logs:
                report(name, speed, logs[speed, name])
                log = logs[speed, name]
                ax.plot(*log[:, :2].T, color=color, lw=2, label=name)
                if log[:, 5].any():
                    ax.plot(*log[-1, :2], "x", color="#b3261e", ms=11, mew=3)
        ax.axhline(apf.D_STOP, color="#999999", lw=1, ls="--")
        ax.set(title=f"{speed:g} m/s", xlabel="Time (s)", ylim=(0, 5))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("True distance to the obstacle (m)")
    axes[0, -1].legend(frameon=False)
    fig.suptitle(("Stopping 1 m from an unmapped pillar with live LiDAR" if OBSTACLE else
                  "Stopping 1 m from the bulkhead with distances from the voxel map") + " (red x: collision)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"{RESULTS.name}.png", dpi=130)
    print("그림 저장:", RESULTS / f"{RESULTS.name}.png")


def main():
    a = [x for x in sys.argv[1:] if x not in ("--obstacle", "--map", MAP)]
    if a == ["plot"]:
        return plot()
    if not a:
        cases = [(m, v) for v in START for m in METHODS]
    elif len(a) == 1 and a[0].replace('.', '').isdigit() and float(a[0]) in START:
        cases = [(m, float(a[0])) for m in METHODS]
    elif len(a) == 2 and a[0] in METHODS and float(a[1]) in START:
        cases = [(a[0], float(a[1]))]
    else:
        sys.exit(__doc__)
    fly(cases)
    plot()


if __name__ == "__main__":
    main()
