"""미리 정한 지점들을 스스로 찾아다닌다. 설계도(CAD)가 있다고 보고, NTNU_BallastTank_Complex 맵에서 플레이를 누른 뒤 실행.

  python -m src.inspection.visit_points --plan        비행하지 않고, 지점과 설계도로 찾은 길만 그린다
  python -m src.inspection.visit_points               model/points.csv의 지점을 적힌 순서대로 간다
  python -m src.inspection.visit_points --points 내파일.csv --near     가까운 지점부터 간다
  python -m src.inspection.visit_points --rule        비교용: 학습한 정책 대신 목표로 곧게 가는 규칙으로 난다

1. 길: 설계도에서 벽과 보강재를 피하는 길을 찾는다. 다른 구획으로 갈 때는 통로 가운데를 지난다.
2. 비행: 그 길의 꺾이는 점마다 학습한 정책이 라이다를 보고 난다. 높이는 규칙으로 맞추고, 안전장치(multi)를 함께 쓴다.
   폭 1.45 m인 통로만은 정해진 규칙으로 줄을 맞춰 지난다.
3. 설계도에 없는 물체를 라이다로 찾으면 지도에 넣고 길을 다시 찾는다. 지점 자체가 막혔으면 건너뛰고 기록한다.
정책이 같은 길에서 두 번 막히면 규칙이 대신 난다. 그 거리는 결과에 따로 적는다.
위치와 속도는 시뮬레이터 참값이다. 결과: results/visit_points/<날짜_시각>/ report.md, path.png, track.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path
import airsim
import numpy as np
from src.control.avoid import nearest_faces, safe_velocity
from src.inspection.auto_inspect import CEILING, D_STOP, FLOOR, GATE_SIDE, GATE_Z, Blocked, Pilot
from src.inspection.voxel_stop import Marks
from src.learning.fly import Drone, ease, load
from src.learning.tank_env import DT, TURN_MAX
from src.planning.cad import FIRST, LOW, PITCH, VOXEL, CadMap, clear_line, find_path
from src.sensors.scanner import CLIMB, FLIP, NAME, Scanner, check_map

ROOT = Path(__file__).resolve().parents[2]
TIGHT = 0.75                             # 길이 없을 때 새 물체와의 여유를 0.95 m에서 여기까지 줄인다. 안전장치의 0.7 m보다 크다
TOP, REACH, HOLD = 1.0, 0.25, 2.0        # 최고 속도 (m/s), 도착으로 보는 거리 (m), 지점에 머무는 시간 (s)
START = np.array([FIRST, 0.0, 3.0])      # --plan에서 출발로 보는 곳


def read_points(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(line for line in f if line.strip() and not line.startswith("#")))
    return [(r["name"], np.array([float(r[k]) for k in "xyz"])) for r in rows]


def comp_of(x):
    return int(round((x - FIRST) / PITCH))


def gates(a, b):
    """a에서 b까지 지나는 통로 앞뒤의 점들"""
    here, there = comp_of(a[0]), comp_of(b[0])
    way = 1 if there > here else -1
    return [np.array([FIRST + PITCH * (k + way / 2) + s * way * GATE_SIDE, 0.0, GATE_Z]) for k in range(here, there, way) for s in (-1, 1)]


def route(cad, blocked, a, b):
    """설계도에서 찾은 a -> b의 꺾은선. 갈 수 없으면 None"""
    line = [np.asarray(a, float)]
    for goal in gates(a, b) + [b]:
        part = find_path(cad, blocked, line[-1], goal)
        if part is None:
            return None
        line += part
    return line


def length(line):
    return np.linalg.norm(np.diff(np.array(line), axis=0), axis=1).sum()


class Visitor(Pilot):
    def __init__(self, c, cad, policy, marks):
        super().__init__(c, cad, Scanner(c))
        self.policy, self.marks, self.body = policy, marks, Drone(c)
        self.body.s.read = lambda: None                  # 라이다는 look()에서 한 번만 읽는다
        self.wide, self.tight = self.blocked, self.blocked.copy()
        self.near_ball = self.ball[np.linalg.norm(self.ball, axis=1) * VOXEL < TIGHT]
        self.fails, self.flown, self.gate, self.replans = 0, dict(policy=0.0, gate=0.0, rule=0.0), False, 0

    def look(self):
        known, now, self.blocked = len(self.new), self.blocked, self.wide
        appeared = super().look()                        # 새 물체를 넓은 여유로 wide에 넣는다
        self.blocked = now
        if appeared:
            near = (self.new[known:][:, None] + self.near_ball).reshape(-1, 3)
            self.tight[tuple(near[self.cad.inside(near)].T)] = True
        return appeared

    def go(self, goal, face, speed, tol=REACH):
        """넓은 여유로 길을 찾고, 없으면 좁은 여유로 한 번 더 찾는다."""
        for self.blocked in (self.wide, self.tight):
            if super().go(goal, face, speed, tol):
                self.blocked = self.wide
                return True
        self.blocked = self.wide
        return False

    def fly_to(self, goal, speed, face, shoot=False, tol=REACH):
        kind = "gate" if self.gate else "rule" if self.policy is None or self.fails >= 2 else "policy"
        before = self.s.position()
        try:
            if kind == "policy":
                self.steer(goal, tol)
            else:
                super().fly_to(goal, 0.5 if self.gate else speed, face, shoot, tol)
                self.marks.path(self.s.position())
        except Blocked:
            self.fails, self.replans = self.fails + 1, self.replans + 1
            raise
        finally:
            self.flown[kind] += np.linalg.norm(self.s.position() - before)

    def steer(self, goal, tol):
        """학습한 정책이 수평으로 난다. 상하는 남은 거리에 비례한 속도"""
        b, began = self.body, time.time()
        b.last, moved_at, moved_from = np.zeros(2), time.time(), None
        limit = 10 + 5 * np.linalg.norm(goal - self.s.position())
        while True:
            tick = time.time()
            appeared = self.look()
            b.points = self.world
            b.sense()
            self.marks.path(b.p)
            off = goal - b.p
            flat = np.linalg.norm(off[:2])
            if np.linalg.norm(off) < tol:
                return
            if self.c.simGetCollisionInfo(NAME).time_stamp != self.s.hit_time:
                raise RuntimeError(f"충돌: 위치 {b.p.round(2)}")
            if appeared and not clear_line(self.blocked, *(self.cad.index(q) for q in (b.p, goal))):
                raise Blocked
            if moved_from is None or np.linalg.norm(b.p - moved_from) > 0.2:
                moved_at, moved_from = tick, b.p
            elif tick - moved_at > 4:
                raise Blocked
            if tick - began > limit:                     # 목표 둘레를 도는 것도 막힌 것으로 본다
                raise Blocked
            climb = self.limit_vertical(b.p, float(np.clip(0.9 * off[2], -CLIMB, CLIMB)))
            if flat < 0.4:                               # 거의 바로 위나 아래: 제자리에서 높이만 맞춘다
                want, turn, b.last = 0.8 * off[:2], 0.0, np.zeros(2)
            else:
                a = ease(np.clip(b.decide(self.policy, goal[:2], TOP), -1, 1), flat, TOP)
                if abs(off[2]) > 0.3:                    # 비스듬한 길에서 수평으로만 앞서가면 길을 벗어난다
                    a[0] = min(a[0], max(0.2, CLIMB * flat / abs(off[2])) / TOP)
                want, turn, b.last = a[0] * TOP * np.array([np.cos(b.yaw), np.sin(b.yaw)]), a[1] * TURN_MAX, a
            z = self.world[:, 2]
            faces = nearest_faces(self.world[(z > FLOOR + 0.15) & (z < CEILING - 0.15)] - b.p)
            safe = safe_velocity(want, b.v, faces, D_STOP)
            self.c.moveByVelocityAsync(*map(float, np.r_[safe, climb] * FLIP), 0.4, airsim.DrivetrainType.MaxDegreeOfFreedom,
                                       airsim.YawMode(True, float(-np.degrees(turn))), vehicle_name=NAME)
            self.track.append((tick, *b.p, *b.v, 0.0, min((d for d, _ in faces), default=np.nan)))
            time.sleep(max(DT - (time.time() - tick), 0))

    def visit(self, goal):
        """반환: 끝난 이유"""
        face = np.array([1.0, 0.0])
        for i, q in enumerate(gates(self.s.position(), goal)):
            self.fails, self.gate = 0, i % 2 == 1        # 통로를 건너는 구간만 규칙으로
            if not self.go(q, face, TOP, 0.12):
                self.gate = False
                return "통로 막힘"
        self.gate, self.fails = False, 0
        if self.tight[tuple(self.cad.index(goal))]:
            return "지점이 물체에 막힘"
        if not self.go(goal, face, TOP):
            return "지점이 물체에 막힘" if self.tight[tuple(self.cad.index(goal))] else "길 없음"
        return "도착"

    def hold(self, goal):
        """지점에 머물며 벗어난 거리(m)를 잰다."""
        out, end = [], time.time() + HOLD
        while time.time() < end:
            p, v = self.s.motion()
            u = np.clip(0.8 * (goal - p) - 0.3 * v, -0.3, 0.3)
            self.c.moveByVelocityAsync(*map(float, u * FLIP), 0.5, vehicle_name=NAME)
            out.append(np.linalg.norm(goal - p))
            time.sleep(0.05)
        return float(np.mean(out[len(out) // 2:]))


def nearest_first(cad, blocked, here, points):
    left, out = list(points), []
    while left:
        cost = [length([here] + gates(here, p) + [p]) for _, p in left]
        out.append(left.pop(int(np.argmin(cost))))
        here = out[-1][1]
    return out


def draw(path, cad, points, lines, track=(), new=(), ends=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [p[0] for _, p in points]
    fig, axes = plt.subplots(2, 1, figsize=(5 + 0.9 * (max(xs) - min(xs)) / 2, 12))
    for ax, b, name, cut in ((axes[0], 1, "y (m)", 5.0), (axes[1], 2, "z (m)", 0.0)):
        flat = np.take(cad.occupied, cad.index([0, cut, cut])[3 - b], axis=3 - b)
        ax.imshow(flat.T, origin="lower", cmap="Greys", vmax=2, interpolation="nearest",
                  extent=(LOW[0], LOW[0] + flat.shape[0] * VOXEL, LOW[b], LOW[b] + flat.shape[1] * VOXEL))
        if len(new):
            ax.plot(new[:, 0], new[:, b], "s", color="#e3a29d", ms=2, zorder=1)
        for line in lines:
            q = np.array(line)
            ax.plot(q[:, 0], q[:, b], "--", color="#f0a020", lw=1.5, zorder=2)
        if len(track):
            ax.plot(track[:, 1], track[:, 1 + b], color="#1f5fbf", lw=1.3, zorder=3)
        for k, (_, p) in enumerate(points):
            ok = ends is None or ends[k] == "도착"
            ax.plot(p[0], p[b], "o", color="#00a37a" if ok else "#d62728", ms=8, zorder=4)
            ax.annotate(str(k + 1), (p[0], p[b]), xytext=(6, 5), textcoords="offset points", fontsize=10)
        ax.set(xlim=(min(xs) - 5, max(xs) + 5), xlabel="x (m)", ylabel=name, aspect="equal")
    axes[0].set_title("Top view (CAD section at z = 5 m)"), axes[1].set_title("Side view (CAD section at y = 0)")
    fig.suptitle("orange: path from CAD, blue: flown, green: reached, red: not reached, pink: objects not in CAD", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=str(ROOT / "model" / "points.csv"))
    ap.add_argument("--near", action="store_true", help="적힌 순서 대신 가까운 지점부터")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--rule", action="store_true")
    ap.add_argument("--policy", default="td3_potential_1")
    ap.add_argument("--nets", default="slow")
    a = ap.parse_args()
    points, cad = read_points(a.points), CadMap()
    blocked = cad.near(0.6)
    bad = [n for n, p in points if not cad.inside(cad.index(p)) or blocked[tuple(cad.index(p))]]
    if bad:
        sys.exit(f"설계도의 벽이나 보강재에서 0.6 m 안이거나 탱크 밖인 지점: {', '.join(bad)}")
    if a.near:
        points = nearest_first(cad, blocked, START, points)
    ends = [START] + [p for _, p in points]
    lines = [route(cad, blocked, u, v) for u, v in zip(ends, ends[1:])]
    for k, ((name, p), line) in enumerate(zip(points, lines)):
        print(f"{k + 1:2d}. {name:14s} {p}  " + (f"길 {length(line):.1f} m" if line else "설계도에서 길을 찾지 못함"))
    if None in lines:
        sys.exit("갈 수 없는 지점이 있습니다.")
    total = sum(map(length, lines))
    print(f"지점 {len(points)}개, 설계도에서 찾은 길 {total:.0f} m")
    out = ROOT / "results" / "visit_points" / ("plan" if a.plan else time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    if a.plan:
        draw(out / "path.png", cad, points, lines)
        return print("그림:", out / "path.png")

    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    check_map(c)
    c.enableApiControl(True, NAME)
    c.armDisarm(True, NAME)
    if c.getMultirotorState(NAME).landed_state == airsim.LandedState.Landed:
        c.takeoffAsync(vehicle_name=NAME).join()
    drone = Visitor(c, cad, None if a.rule else load(a.policy, a.nets), Marks(c, [(p, np.array([0, 0, -0.3])) for _, p in points]))
    rows, began, stopped = [], time.time(), ""
    try:
        for k, (name, p) in enumerate(points):
            t = time.time()
            drone.marks.goal(k, Marks.ORANGE)
            end = drone.visit(p)
            off = drone.hold(p) if end == "도착" else None
            if end == "도착":
                drone.marks.goal(k, Marks.GREEN)
            rows.append((name, end, time.time() - t, off))
            print(f"{k + 1:2d}. {name:14s} {end}  {rows[-1][2]:.0f}초" + (f"  지점에서 {off * 100:.0f} cm" if off is not None else ""), flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        stopped = str(e) or "사용자가 멈춤"
        rows.append((points[len(rows)][0], "충돌" if stopped.startswith("충돌") else "멈춤", time.time() - t, None))
        print("중단:", stopped)
    finally:
        c.hoverAsync(vehicle_name=NAME)
    took = time.time() - began
    rows += [(n, "가지 못함", 0.0, None) for n, _ in points[len(rows):]]
    track = np.array(drone.track)
    if len(track):
        track[:, 0] -= track[0, 0]
        np.savetxt(out / "track.csv", track, delimiter=",", fmt="%.3f", comments="", header="time_s,x,y,z,vx,vy,vz,nearest_m")
    f, ok = drone.flown, sum(r[1] == "도착" for r in rows)
    text = [f"지점 {len(points)}개 중 **{ok}개 도착**, {stopped or '충돌 없음'}, {took:.0f}초", "",
            f"- 난 방법: {'규칙' if a.rule else a.policy + ' + 안전장치'}, 위치는 시뮬레이터 참값",
            f"- 난 거리: 정책 {f['policy']:.0f} m, 통로를 건너는 규칙 {f['gate']:.0f} m, 대신 난 규칙 {f['rule']:.0f} m (곧은 거리의 합)",
            f"- 길을 다시 찾은 횟수: {drone.replans}, 설계도에 없는 칸 {len(drone.new)}개 발견",
            f"- 라이다로 본 가장 가까운 거리: {np.nanmin(track[:, 7]) if len(track) else float('nan'):.2f} m", "",
            "| 순서 | 지점 | 결과 | 시간 | 머문 동안 지점과의 거리 |", "|---|---|---|---|---|"]
    text += [f"| {k + 1} | {n} | {e} | {t:.0f}초 | {'' if o is None else f'{o * 100:.0f} cm'} |" for k, (n, e, t, o) in enumerate(rows)]
    (out / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    draw(out / "path.png", cad, points, lines, track, drone.new * VOXEL + LOW + VOXEL / 2, [r[1] for r in rows])
    print("\n".join(text), "\n결과:", out, "\n착륙 중...")
    c.landAsync(timeout_sec=40, vehicle_name=NAME).join()
    c.armDisarm(False, NAME)
    c.enableApiControl(False, NAME)


if __name__ == "__main__":
    main()
