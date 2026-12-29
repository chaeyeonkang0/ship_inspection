"""학습한 정책으로 AirSim 드론을 난다. NTNU_BallastTank_Pipes 맵에서 플레이를 누른 뒤 실행.

  python -m src.learning.fly                          TD3(속도 기반 a*)로 목표 10개, 1 m/s
  python -m src.learning.fly td3_velocity_0 --safe    안전장치(multi)를 함께 쓴다
  python -m src.learning.fly velocity --top 2         학습 없이 참조 행동만 (velocity | distance)
  python -m src.learning.fly td3_none_3 --top 2 --goals 20
  python -m src.learning.fly td3_potential_0 --nets slow --complex     속도를 넣은 포텐셜로 학습한 정책, 복잡한 탱크
  --nets  progress: 목표에 가까워지면 점수를 주는 보상 (기본), slow: 거기에 목표 근처 감속을 더한 a*, old: 기준 논문의 보상
  --ease  목표 근처에서 전진 속도를 줄인다. 학습에 쓴 a*와 같은 규칙이고, 기준 논문도 비행할 때 목표 근처의 속도를 조정했다
  --complex  NTNU_BallastTank_Complex 맵에서 난다. 목표점은 그 맵의 물체에서도 1.3 m 넘게 떨어진 곳으로 고른다

높이 3 m에서 1번 구획 안의 무작위 목표점을 차례로 간다. 배관과 기둥의 위치는 드론에게 알려 주지 않고 라이다로만 본다.
한 목표에 20초가 넘게 걸리면 실패로 보고 그 목표로 옮겨 다음을 이어 간다. 위치와 속도는 시뮬레이터 참값이다.
신경망 파일(.npz)은 PyTorch 환경에서 python -m src.learning.train export 로 만든다.
"""
import argparse
import json
import time
from pathlib import Path
import airsim
import numpy as np
from src.control.avoid import HEIGHT_BAND, nearest_faces, safe_velocity
from src.control.reference_action import REFERENCES
from src.learning.tank_env import ANGLES, DT, HALF, REACH, SIGHT, TURN_MAX, wrap
from src.sensors.scanner import CLIMB, FLIP, NAME, Scanner, check_map
from src.simulator.add_obstacles import LAYOUT

ROOT = Path(__file__).resolve().parents[2]
CENTER, HEIGHT = np.array([0.1, 0.0]), 3.0       # 1번 구획 가운데 x, y와 비행 높이 (m)
POLES = [(np.array(at[:2]) + CENTER, d / 2) for name, at, d, _, axis in LAYOUT if axis == "z"]     # 목표점 고르기와 채점용
LIMIT, SAFE_STOP = 20.0, 0.7                     # 목표 하나의 제한 시간 (s), 안전장치의 최소 거리 (m)


NETS = dict(old="learning", progress="learning_progress", slow="learning_slow")


def complex_points():
    """복잡한 탱크에서 1번 구획에 넣은 물체의 표면 점 (x, y). 비행 높이 근처만. 목표점 고르기와 그림에만 쓴다."""
    from src.simulator.complex_tank import load as items, surface
    p = np.concatenate([surface(i) for i in items() if i[0] == 1])
    return p[np.abs(p[:, 2] - HEIGHT) < HEIGHT_BAND, :2]


def load(name, nets):
    """신경망 파일 -> 관측을 행동으로 바꾸는 함수"""
    f = ROOT / "data" / NETS[nets] / f"{name}.npz"
    if not f.exists():
        raise SystemExit(f"{f}가 없습니다. PyTorch 환경에서 python -m src.learning.train export 를 실행하세요.")
    w = np.load(f)

    def act(x):
        for i in (0, 2):
            x = np.maximum(w[f"{i}.weight"] @ x + w[f"{i}.bias"], 0)
        return np.tanh(w["4.weight"] @ x + w["4.bias"])
    return act


def goals(count, seed, things=None):
    """출발점과 목표점들. 학습 때와 같게 절반은 벽 앞 1.0~1.3 m, 기둥에서는 1.3 m 넘게 떨어진 곳."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < count + 1:
        g = rng.uniform(-1, 1, 2) * (HALF - 1.3)
        if rng.random() < 0.5:
            k = rng.integers(2)
            g[k] = rng.choice([-1, 1]) * (HALF[k] - rng.uniform(1.0, 1.3))
        g = g + CENTER
        clear = (all(np.linalg.norm(g - p) - r > 1.3 for p, r in POLES) if things is None
                 else np.linalg.norm(things - g, axis=1).min() > 1.3)
        if clear and (not out or np.linalg.norm(g - out[-1]) > 2):
            out.append(g)
    return out


class Drone:
    def __init__(self, c):
        self.c, self.s, self.last = c, Scanner(c), np.zeros(2)
        self.points, self.stamp = np.zeros((0, 3)), 0

    def sense(self):
        k = self.c.getMultirotorState(NAME).kinematics_estimated
        self.p = self.s.to_ship(k.position.to_numpy_array())
        self.v = (k.linear_velocity.to_numpy_array() * FLIP)[:2]
        self.yaw = -airsim.to_eularian_angles(k.orientation)[2]          # 선박 좌표는 왼쪽이 +
        self.spin = -k.angular_velocity.z_val
        scan = self.s.read()
        if scan:
            self.points = scan[1] @ scan[2][:3, :3].T + scan[2][:3, 3]
        near = self.points - self.p
        self.near = near[np.abs(near[:, 2]) < HEIGHT_BAND]
        self.gap = np.linalg.norm(self.near[:, :2], axis=1).min() if len(self.near) else np.inf

    def rays(self):
        """학습 환경과 같은 방향 36개의 거리. 방향마다 ±1.5도 안에서 가장 가까운 점."""
        way = wrap(np.arctan2(self.near[:, 1], self.near[:, 0]) - self.yaw)
        dist = np.linalg.norm(self.near[:, :2], axis=1)
        out = np.full(len(ANGLES), SIGHT)
        k = np.round((way + np.pi) / (2 * np.pi) * len(ANGLES)).astype(int) % len(ANGLES)
        ok = np.abs(wrap(way - ANGLES[k])) < np.radians(1.5)
        np.minimum.at(out, k[ok], dist[ok])
        return out

    def body_speed(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([c * self.v[0] + s * self.v[1], -s * self.v[0] + c * self.v[1]])

    def decide(self, policy, goal, top):
        to = goal - self.p[:2]
        angle, dist = wrap(np.arctan2(to[1], to[0]) - self.yaw), np.linalg.norm(to)
        if callable(policy):
            return policy(np.r_[self.rays() / SIGHT, np.sin(angle), np.cos(angle), min(dist, 5) / 5,
                                self.body_speed() / 2, self.spin / TURN_MAX, top / 2, self.last])
        faces = nearest_faces(self.near)                 # 학습 없는 참조 행동: 라이다가 본 면으로 계산
        d = np.array([[f[0] for f in faces] or [9.0]])
        side = np.array([[wrap(np.arctan2(f[1][1], f[1][0]) - self.yaw) for f in faces] or [0.0]])
        return REFERENCES[policy](np.array([angle]), d, side, self.body_speed()[None], np.array([top]))[0]

    def command(self, a, top, safe):
        """행동 [전진, 회전]을 속도 명령으로. 돌려주는 값은 안전장치가 속도를 바꿨는지."""
        want = a[0] * top * np.array([np.cos(self.yaw), np.sin(self.yaw)])
        u = safe_velocity(want, self.v, nearest_faces(self.near), SAFE_STOP) if safe else want
        climb = np.clip(HEIGHT - self.p[2], -CLIMB, CLIMB)
        self.c.moveByVelocityAsync(*map(float, np.r_[u, climb] * FLIP), 0.4, airsim.DrivetrainType.MaxDegreeOfFreedom,
                                   airsim.YawMode(True, float(-np.degrees(a[1] * TURN_MAX))), vehicle_name=NAME)
        self.last = a
        return np.linalg.norm(u - want) > 0.05

    def put(self, at, height=HEIGHT):
        """드론을 그 위치로 옮기고, 떨어지지 않고 가만히 떠 있는 것을 확인한다 (첫 출발과 실패했을 때)."""
        ned = np.r_[at, height] * FLIP - self.s.offset
        self.c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(*map(float, ned)), airsim.to_quaternion(0, 0, 0)), True, NAME)
        calm, end = 0, time.time() + 40
        while calm < 10:                                 # 1초 동안 제자리에 있어야 출발
            if time.time() > end:
                raise SystemExit("드론이 출발 위치에 멈추지 못했습니다. 플레이를 다시 누르고 실행하세요.")
            if self.c.getMultirotorState(NAME).landed_state == airsim.LandedState.Landed:
                self.c.takeoffAsync(vehicle_name=NAME).join()        # 옮긴 직후 바닥에 떨어졌으면 다시 뜬다
            self.sense()
            off = np.r_[at, height] - self.p
            self.c.moveByVelocityAsync(*map(float, np.clip(off, -1, 1) * FLIP), 0.5, airsim.DrivetrainType.MaxDegreeOfFreedom,
                                       airsim.YawMode(False, 0), vehicle_name=NAME)
            calm = calm + 1 if np.linalg.norm(off) < 0.25 and np.linalg.norm(self.v) < 0.2 else 0
            time.sleep(0.1)
        self.last = np.zeros(2)
        self.hit = self.c.simGetCollisionInfo(NAME).time_stamp


def ease(a, dist, top):
    """목표까지 남은 거리에 맞춰 전진을 제한한다. 그대로 두면 1 m/s에서 회전 반지름이 0.67 m라 목표 둘레를 돈다."""
    return np.array([min(a[0], max(0.25, 0.9 * dist) / top), a[1]])


def trip(drone, policy, goal, top, safe, slow=False):
    began, track, fixed = time.time(), [], 0
    while True:
        tick = time.time()
        drone.sense()
        track.append((tick - began, *drone.p, *drone.v, drone.gap))
        end = None
        if drone.c.simGetCollisionInfo(NAME).time_stamp != drone.hit:
            end = "충돌"
        elif np.linalg.norm(goal - drone.p[:2]) < REACH:
            end = "도착"
        elif tick - began > LIMIT:
            end = "시간 초과"
        if end:
            return end, np.array(track), fixed / len(track)
        a = np.clip(drone.decide(policy, goal, top), -1, 1)
        if slow:
            a = ease(a, np.linalg.norm(goal - drone.p[:2]), top)
        fixed += drone.command(a, top, safe)
        time.sleep(max(DT - (time.time() - tick), 0))


def draw(path, title, points, trips, things=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.add_patch(plt.Rectangle(CENTER - HALF, *(2 * HALF), fill=False, color="#555555", lw=2))
    for p, r in POLES if things is None else ():
        ax.add_patch(plt.Circle(p, r, color="#555555"))
    if things is not None:
        ax.plot(*things.T, ".", color="#555555", ms=2)
    for (end, t, _), g in zip(trips, points[1:]):
        ax.plot(t[:, 1], t[:, 2], color={"도착": "#257de0", "충돌": "#d62728"}.get(end, "#f47230"), lw=1.5)
        ax.plot(*g, "o", color="#00a37a", ms=6)
    ax.set(title=title, xlabel="x (m)", ylabel="y (m)", aspect="equal")
    fig.text(0.5, 0.01, "blue: arrived, orange: timed out, red: crashed, green: goals, gray: walls and poles", ha="center", fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", nargs="?", default="td3_velocity_0")
    ap.add_argument("--top", type=float, default=1.0)
    ap.add_argument("--goals", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--safe", action="store_true")
    ap.add_argument("--nets", choices=NETS, default="progress")
    ap.add_argument("--complex", action="store_true")
    ap.add_argument("--ease", action="store_true")
    a = ap.parse_args()
    policy = a.policy if a.policy in REFERENCES else load(a.policy, a.nets)
    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    check_map(c)
    c.enableApiControl(True, NAME)
    c.armDisarm(True, NAME)
    if c.getMultirotorState(NAME).landed_state == airsim.LandedState.Landed:
        c.takeoffAsync(vehicle_name=NAME).join()
    things = complex_points() if a.complex else None
    drone, points, trips = Drone(c), goals(a.goals, a.seed, things), []
    drone.put(points[0])
    for i, g in enumerate(points[1:]):
        trips.append(trip(drone, policy, g, a.top, a.safe, a.ease))
        end, t, fixed = trips[-1]
        print(f"{i + 1:2d}. {end}  {t[-1, 0]:4.1f}초  최소 거리 {t[:, 6].min():.2f} m  높이 {t[:, 3].min():.1f}~{t[:, 3].max():.1f} m", flush=True)
        if end != "도착":
            drone.put(g)
    c.hoverAsync(vehicle_name=NAME).join()
    ends = [t[0] for t in trips]
    took = [t[1][-1, 0] for t in trips if t[0] == "도착"]
    r = dict(policy=a.policy + ("" if a.nets == "progress" or a.policy in REFERENCES else f"_{a.nets}"), map="complex" if a.complex else "pipes", safe=a.safe, ease=a.ease, top=a.top, goals=a.goals, seed=a.seed,
             arrive=ends.count("도착"), crash=ends.count("충돌"), late=ends.count("시간 초과"),
             time=float(np.mean(took)) if took else None, nearest=float(min(t[1][:, 6].min() for t in trips)),
             fixed=float(np.mean([t[2] for t in trips])))
    name = f"{r['policy']}{'_ease' if a.ease else ''}{'_safe' if a.safe else ''}{'_complex' if a.complex else ''}_{a.top:g}"
    out = ROOT / "results" / "policy_flight"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    draw(out / f"{name}.png", f"{name.replace('_', ' ')} m/s", points, trips, things)
    print(f"{name}: 도착 {r['arrive']}/{a.goals}  충돌 {r['crash']}  시간 초과 {r['late']}  평균 {r['time'] or 0:.1f}초  "
          f"최소 거리 {r['nearest']:.2f} m  안전장치가 고친 비율 {r['fixed'] * 100:.0f}%")


if __name__ == "__main__":
    main()
