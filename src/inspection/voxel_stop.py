"""복셀맵 표면의 1 m 앞까지 학습한 정책으로 날아가 멈춘다. 복셀맵을 만든 맵에서 플레이를 누른 뒤 실행.

  python -m src.inspection.voxel_stop --plan          비행하지 않고 멈출 자리만 뽑아 확인
  python -m src.inspection.voxel_stop                 1번 구획에서 10곳
  python -m src.inspection.voxel_stop --slam          위치와 속도도 시뮬레이터 대신 비행 중 SLAM으로 구한다
  python -m src.inspection.voxel_stop --map data/scans/<폴더> --comp 2 --count 20

1. 자리: 복셀맵의 빈 칸에서 막힌 칸의 겉면까지 정확히 1 m인 곳을 고른다. 설계도(CAD)와 물체 배치는 쓰지 않는다.
2. 이동: 학습한 정책이 라이다를 보고 그 근처까지 난다. 높이는 복셀맵의 위아래 빈 거리를 보며 맞춘다.
3. 정지: 0.4 m 안에 들어오면 정해진 규칙으로 표면을 바라보고, 복셀 표면까지 거리가 1 m가 되게 맞춰 2초 머문다.
언리얼 화면에는 멈출 자리(초록 점과 번호), 거기서 표면까지 1 m(노란 화살표), 지금 가는 자리(노란 큰 점), 지나온 길(하늘색)을 그린다.
채점: 머무는 동안의 거리를 복셀 표면과 실제 표면에서 따로 잰다. 실제 표면은 채점에만 쓴다.
결과: results/voxel_stop/<이름>.json, .png
"""
import argparse
import json
import time
from pathlib import Path
import airsim
import numpy as np
from src.control.avoid import nearest_faces, safe_velocity
from src.control.reference_action import vertical_reference
from src.learning.fly import CENTER, SAFE_STOP, Drone, ease, load
from src.learning.tank_env import DT, HALF, TURN_MAX, wrap
from src.mapping.distance_map import FREE, UNKNOWN, VoxelSurface, covering_map
from src.planning.cad import PITCH
from src.sensors.scanner import CLIMB, FLIP, NAME, SHIP, check_map

ROOT = Path(__file__).resolve().parents[2]
STOP, LOW, HIGH = 1.0, 1.5, 8.0          # 표면에서 멈추는 거리, 점검 높이의 범위 (m)
CLOSE, HOLD, LIMIT = 0.4, 2.0, 45.0      # 정지 단계로 넘어가는 거리 (m), 머무는 시간, 한 곳의 제한 시간 (s)
TOP = 1.0


def stops(surface, comp, count, seed=0, slope=0.35, gap=1.5):
    """복셀 표면에서 1 m인 자리들. [(위치, 표면 쪽 방향)]  가까운 순서로 이어서 난다."""
    rng, found = np.random.default_rng(seed), []
    middle = np.r_[CENTER + (PITCH * (comp - 1), 0), 0]
    for _ in range(20000):
        if len(found) == count:
            break
        p = middle + np.r_[rng.uniform(-HALF, HALF), rng.uniform(LOW, HIGH)]
        for _ in range(15):                      # 가장 가까운 표면을 따라 1 m가 되는 곳으로 옮긴다
            d, way = surface.nearest(p)
            if d >= surface.reach or abs(d - STOP) < 0.01:
                break
            p = p + (d - STOP) * way
        i = tuple(np.floor((p - surface.low) / surface.voxel).astype(int))
        inside = (np.abs(p[:2] - middle[:2]) < HALF - 0.6).all() and LOW <= p[2] <= HIGH
        if (abs(d - STOP) < 0.02 and inside and abs(way[2]) < slope and surface.state[i] == FREE       # 옆을 향한 표면만
                and surface.nearest(p, UNKNOWN)[0] > 0.7                 # 아직 못 본 곳 바로 앞은 피한다
                and all(np.linalg.norm(p - q) > gap for q, _ in found)):
            found.append((p, way))
    order, left = [], found
    here = middle + (0, 0, 3)
    while left:
        k = int(np.argmin([np.linalg.norm((p - here) * (1, 1, 3)) for p, _ in left]))      # 상하는 느리므로 비싸게 친다
        order.append(left.pop(k))
        here = order[-1][0]
    return order


class Marks:
    """멈출 자리와 지나온 길을 언리얼 화면에 그린다. 그림일 뿐이라 라이다에는 잡히지 않는다."""
    GREEN, YELLOW, ORANGE, BLUE = [0.0, 1.0, 0.2, 1.0], [1.0, 0.9, 0.0, 1.0], [1.0, 0.35, 0.0, 1.0], [0.1, 0.4, 1.0, 1.0]

    def __init__(self, c, plan, fresh=True):
        self.c, self.plan, self.last = c, plan, None
        self.ship = c.simGetObjectPose(SHIP).position.to_numpy_array()
        if fresh:
            c.simFlushPersistentMarkers()        # 앞에서 그린 것을 지운다
        spots, ends = [self.at(p) for p, _ in plan], [self.at(p + way * STOP) for p, way in plan]
        c.simPlotPoints(spots, self.GREEN, 20, is_persistent=True)
        c.simPlotArrows(spots, ends, self.YELLOW, 4, 12, is_persistent=True)
        c.simPlotStrings([str(k + 1) for k in range(len(plan))], [self.at(p + (0, 0, 0.25)) for p, _ in plan], 3, self.GREEN, 3600)

    def at(self, p):
        return airsim.Vector3r(*map(float, p * FLIP + self.ship))

    def goal(self, k, color):
        self.c.simPlotPoints([self.at(self.plan[k][0])], color, 30, is_persistent=True)

    def path(self, p):
        if self.last is not None and np.linalg.norm(p - self.last) > 1.5:
            self.last = None                     # 드론을 옮긴 곳은 잇지 않는다
        if self.last is None or np.linalg.norm(p - self.last) > 0.15:
            if self.last is not None:
                self.c.simPlotLineList([self.at(self.last), self.at(p)], self.BLUE, 4, is_persistent=True)
            self.last = p.copy()


class Inspector(Drone):
    def __init__(self, c, surface, scanner=None):
        super().__init__(c)
        self.true, self.surface, self.slam = self.s, surface, scanner is not None
        self.s = scanner or self.s

    def sense(self):
        super().sense()
        self.climb = -self.c.getMultirotorState(NAME).kinematics_estimated.linear_velocity.z_val
        self.at = self.p                         # 채점용 참값
        if self.slam:
            self.p, v = self.s.motion()
            self.v, self.climb = v[:2], v[2]
            near = self.points - self.p
            self.near = near[np.abs(near[:, 2]) < 0.6]

    def send(self, v, turn, safe):
        """선박 좌표 속도와 회전(rad/s). safe면 라이다가 본 면에서 멈출 수 있는 속도까지만 낸다."""
        flat = safe_velocity(v[:2], self.v, nearest_faces(self.near), SAFE_STOP) if safe else v[:2]
        self.c.moveByVelocityAsync(*map(float, np.r_[flat, v[2]] * FLIP), 0.4, airsim.DrivetrainType.MaxDegreeOfFreedom,
                                   airsim.YawMode(True, float(-np.degrees(turn))), vehicle_name=NAME)

    def rise(self, goal):
        return CLIMB * vertical_reference(goal[2] - self.p[2], *self.surface.above_below(self.p), self.climb)

    def approach(self, policy, goal, safe):
        """학습한 정책이 수평으로 난다."""
        a = ease(np.clip(self.decide(policy, goal[:2], TOP), -1, 1), np.linalg.norm(goal[:2] - self.p[:2]), TOP)
        self.last = a
        self.send(np.r_[a[0] * TOP * np.array([np.cos(self.yaw), np.sin(self.yaw)]), self.rise(goal)], a[1] * TURN_MAX, safe)

    def settle(self, goal, way):
        """표면을 바라보고 복셀 표면까지 거리를 1 m로 맞춘다."""
        d, to = self.surface.nearest(self.p)
        side = goal - self.p
        side = side - (side @ way) * way         # 표면을 따라가는 쪽은 목표 자리로, 표면 쪽은 거리로 맞춘다
        v = 0.8 * side + 0.8 * (d - STOP) * to - 0.3 * np.r_[self.v, self.climb]
        v = v / max(np.linalg.norm(v[:2]) / 0.3, abs(v[2]) / CLIMB, 1)
        turn = np.clip(1.5 * wrap(np.arctan2(way[1], way[0]) - self.yaw), -1, 1)
        self.last = np.zeros(2)
        self.send(v, turn, False)
        return d


def visit(drone, policy, goal, way, safe, marks):
    """반환: (끝난 이유, 경로, 멈춘 뒤의 기록)"""
    began, track, held, calm = time.time(), [], [], None
    settling = False
    while True:
        tick = time.time()
        drone.sense()
        marks.path(drone.at)
        track.append((tick - began, *drone.at, *drone.p, drone.gap))
        if drone.c.simGetCollisionInfo(NAME).time_stamp != drone.hit:
            return "충돌", track, held
        if tick - began > LIMIT:
            return "시간 초과", track, held
        off = goal - drone.p
        settling = settling or (np.linalg.norm(off[:2]) < CLOSE and abs(off[2]) < CLOSE)
        if settling:
            d = drone.settle(goal, way)
            still = np.linalg.norm(off) < 0.15 and abs(d - STOP) < 0.1 and np.linalg.norm(drone.v) < 0.1
            calm = calm or (tick if still else None)
            if calm:
                held.append((*drone.at, *drone.p, d))
                if tick - calm > HOLD:
                    return "정지", track, held
        elif np.linalg.norm(off[:2]) < CLOSE:    # 자리의 위나 아래: 수평은 제자리에서 높이만 맞춘다
            drone.last = np.zeros(2)
            drone.send(np.r_[0.8 * off[:2], drone.rise(goal)], 0, safe)
        else:
            drone.approach(policy, goal, safe)
        time.sleep(max(DT - (time.time() - tick), 0))


def real_surface(comp):
    """실제 표면의 점 (채점용): CAD와 레벨에 넣은 물체"""
    from src.planning.cad import surface_points
    from src.simulator.complex_tank import load as items, surface
    p = np.concatenate([surface_points()[0], *[surface(i, 0.03) for i in items() if abs(i[0] - comp) <= 1]])
    return p[np.abs(p[:, 0] - CENTER[0] - PITCH * (comp - 1)) < 7]


def draw(path, surface, comp, plan, done):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = CENTER[0] + PITCH * (comp - 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    cells = surface.low + (np.argwhere(surface.state == 2) + 0.5) * surface.voxel
    cells = cells[np.abs(cells[:, 0] - x) < 5.6]
    for ax, b, keep in ((axes[0], 1, (cells[:, 2] > LOW) & (cells[:, 2] < HIGH)), (axes[1], 2, np.abs(cells[:, 1]) < 4)):
        c = np.unique(cells[keep][:, [0, b]].round(2), axis=0)
        ax.plot(*c.T, "s", color="#c4c4c4", ms=2)
        for end, track, _ in done:
            t = np.array(track)
            ax.plot(t[:, 1], t[:, 1 + b], color={"정지": "#257de0", "충돌": "#d62728"}.get(end, "#f47230"), lw=1.4)
        for k, (p, way) in enumerate(plan):
            ax.plot(p[0], p[b], "o", color="#00a37a", ms=6)
            ax.annotate("", (p[0] + way[0] * STOP, p[b] + way[b] * STOP), (p[0], p[b]), arrowprops=dict(arrowstyle="->", color="#00a37a"))
            ax.text(p[0] + 0.1, p[b] + 0.1, str(k + 1), fontsize=8)
        ax.set(xlabel="x (m)", ylabel=("y (m)", "z (m)")[b - 1], aspect="equal")
    axes[0].set_title("Top view, voxels at inspection heights"), axes[1].set_title("Side view")
    fig.text(0.5, 0.01, "green: stops 1 m from the voxel surface, arrow: surface, blue: stopped, orange: timed out, red: crashed, gray: voxels", ha="center", fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="td3_potential_1")
    ap.add_argument("--nets", default="slow")
    ap.add_argument("--map", help="복셀맵 폴더. 없으면 그 구획이 들어 있는 가장 최근 것")
    ap.add_argument("--comp", type=int, default=1)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-safe", action="store_true", help="이동할 때 안전장치를 끈다")
    ap.add_argument("--slam", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    path = Path(a.map) / "tsdf_map.npz" if a.map else covering_map([a.comp])
    surface = VoxelSurface(path)
    plan = stops(surface, a.comp, a.count, a.seed)
    print(f"복셀맵 {path.parent.name}, 구획 {a.comp}: 멈출 자리 {len(plan)}곳")
    for k, (p, way) in enumerate(plan):
        print(f"{k + 1:2d}. 위치 {p.round(2)}  복셀 표면까지 {surface.nearest(p)[0]:.2f} m")
    out = ROOT / "results" / "voxel_stop"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a.policy}_comp{a.comp}{'_slam' if a.slam else ''}{'_nosafe' if a.no_safe else ''}"
    if a.plan:
        return draw(out / f"plan_comp{a.comp}.png", surface, a.comp, plan, [])
    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    check_map(c)
    c.enableApiControl(True, NAME)
    c.armDisarm(True, NAME)
    if c.getMultirotorState(NAME).landed_state == airsim.LandedState.Landed:
        c.takeoffAsync(vehicle_name=NAME).join()
    policy, scanner = load(a.policy, a.nets), None
    first = np.r_[CENTER + (PITCH * (a.comp - 1), 0), 3.0]
    Drone(c).put(first[:2], first[2])
    if a.slam:
        from src.localization.online import SlamScanner
        c.hoverAsync(vehicle_name=NAME).join()
        scanner = SlamScanner(c)
    drone, done, marks = Inspector(c, surface, scanner), [], Marks(c, plan)
    drone.hit = c.simGetCollisionInfo(NAME).time_stamp
    try:
        for k, (goal, way) in enumerate(plan):
            marks.goal(k, marks.ORANGE)
            done.append(visit(drone, policy, goal, way, not a.no_safe, marks))
            marks.goal(k, marks.GREEN)
            end, track, held = done[-1]
            print(f"{k + 1:2d}. {end}  {track[-1][0]:4.1f}초" + (f"  복셀 표면까지 {np.mean([h[6] for h in held]):.2f} m" if held else ""), flush=True)
            if end == "충돌":
                if a.slam:
                    break                        # 옮기면 SLAM이 위치를 잃는다
                drone.put(goal[:2], goal[2])
    finally:
        c.hoverAsync(vehicle_name=NAME)
        if scanner:
            print(scanner.report())
            scanner.close()
    real, rows = real_surface(a.comp), []
    for (goal, way), (end, track, held) in zip(plan, done):
        r = dict(end=end, time=round(track[-1][0], 1), goal=goal.round(3).tolist(), nearest_lidar=round(min(t[7] for t in track), 2))
        if end == "정지":
            h = np.array(held)
            r["voxel"] = round(float(np.mean([surface.nearest(p)[0] for p in h[:, :3]])), 3)       # 참값 위치에서 복셀 표면까지
            r["real"] = round(float(np.mean([np.linalg.norm(real - p, axis=1).min() for p in h[::4, :3]])), 3)
            r["off"] = round(float(np.linalg.norm(h[:, :3] - goal, axis=1).mean()), 3)
        rows.append(r)
    ok = [r for r in rows if r["end"] == "정지"]
    total = dict(policy=a.policy, map=path.parent.name, comp=a.comp, seed=a.seed, safe=not a.no_safe, slam=a.slam, planned=len(plan),
                 stopped=len(ok), crash=sum(r["end"] == "충돌" for r in rows), late=sum(r["end"] == "시간 초과" for r in rows), stops=rows)
    (out / f"{name}.json").write_text(json.dumps(total, indent=1, ensure_ascii=False), encoding="utf-8")
    draw(out / f"{name}.png", surface, a.comp, plan, done)
    print(f"{name}: 정지 {len(ok)}/{len(plan)}  충돌 {total['crash']}  시간 초과 {total['late']}")
    if ok:
        for key, text in (("voxel", "복셀 표면까지"), ("real", "실제 표면까지"), ("off", "정한 자리와의 차이")):
            v = np.array([r[key] for r in ok])
            print(f"  {text}  평균 {v.mean():.2f} m  (최소 {v.min():.2f}, 최대 {v.max():.2f})")


if __name__ == "__main__":
    main()
