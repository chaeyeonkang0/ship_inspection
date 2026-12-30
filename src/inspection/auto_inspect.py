"""CAD로 계획하고 스스로 나는 점검 비행. NTNU_BallastTank 맵에서 플레이를 누른 뒤 실행.

  python -m src.inspection.auto_inspect 1                 1번 구획의 네 벽 (약 15~20분)
  python -m src.inspection.auto_inspect 1 --walls left    왼쪽 벽만. left | right | front | back, 쉼표로 여러 개
  python -m src.inspection.auto_inspect 1 --plan          비행하지 않고 계획 그림만
  --slam 을 붙이면 시뮬레이터 위치 대신 SLAM(라이다, 아래 카메라의 고도, IMU)이 구한 위치와 속도로 난다.

1. 계획: CAD에서 벽마다 1 m 앞의 촬영 경로를 만든다 (사전 지도).
2. 이동: 구획 사이는 CAD 위에서 A*로 통로를 찾아간다.
   통로는 앞뒤 1.15 m에서 줄을 맞춰 한가운데로 지난다.
3. 안전: 수평은 라이다로 모든 방향의 면을 보고 멈출 수 있는 속도까지만 낸다 (multi).
   라이다가 못 보는 위아래는 CAD와 찾은 새 물체로 같은 제한을 건다.
4. 새 물체: 라이다가 CAD에 없는 것을 찾으면 지도에 넣고 돌아가는 길을 다시 찾는다.
결과: results/inspection/<날짜_시각>/ 에 경로, 새 물체, 점검률. 스캔은 data/scans/에 저장.
--slam이 없으면 위치는 시뮬레이터 참값이다. 점검률은 카메라 시야로 계산한 것이며 사진은 저장하지 않는다.
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import airsim
import numpy as np
from src.control.apf import A_BRAKE, TAU
from src.control.avoid import nearest_faces, safe_velocity
from src.planning.cad import CadMap, FIRST, LOW, PITCH, VOXEL, clear_line, find_path
from src.planning.sweep import CEILING, FLOOR, WALLS, footprint, seen, wall_sweeps, wall_target
from src.sensors.scanner import FLIP, NAME, Scanner, check_map, limit, merge, new_folder

ROOT = Path(__file__).resolve().parents[2]
SWEEP, TRAVEL = 1.0, 1.0         # 점검 / 이동 속도 (m/s)
D_STOP = 0.7                     # 어떤 물체에도 이보다 가까이 가지 않는다 (m)
CAD_MARGIN, NEW_MARGIN = 0.6, 0.95       # 경로가 CAD / 새 물체에서 떨어지는 거리 (m)
UP_DOWN_STOP = 0.45              # 위아래 물체와 드론 중심 사이의 최소 거리 (m)
GATE_Z, GATE_SIDE = 5.0, 1.15    # 통로 가운데 높이, 통로 앞뒤에서 줄을 맞추는 거리 (m)
NEW_HITS = 4                     # 이만큼 맞아야 새 물체의 칸으로 인정


class Blocked(Exception):
    """새 물체나 정체로 길을 다시 찾아야 함"""


class Pilot:
    def __init__(self, c, cad, scanner):
        self.c, self.cad, self.s = c, cad, scanner
        self.helper = ThreadPoolExecutor(1)
        self.blocked = cad.near(CAD_MARGIN)
        self.known = cad.near(0.3)               # 라이다 점이 여기 안이면 CAD에 있는 구조물
        self.hits = np.zeros(cad.shape, np.uint16)
        self.new = np.zeros((0, 3), int)         # 새 물체의 칸
        self.solid = cad.occupied.copy()         # CAD + 새 물체
        self.world = np.zeros((0, 3))
        self.shots, self.track = [], []
        r = int(np.ceil(NEW_MARGIN / VOXEL))
        ball = np.argwhere(np.ones((2 * r + 1,) * 3)) - r
        self.ball = ball[np.linalg.norm(ball, axis=1) * VOXEL < NEW_MARGIN]

    def look(self):
        """라이다를 읽고, 새 물체가 나타났으면 True."""
        scan = self.s.read()
        if scan is None:
            return False
        self.world, self.eye = scan[1] @ scan[2][:3, :3].T + scan[2][:3, 3], scan[2][:3, 3]
        self.s.capture(scan)
        ijk = self.cad.index(self.fixed(self.world))
        ijk = ijk[self.cad.inside(ijk)]
        ijk = ijk[~self.known[tuple(ijk.T)]]
        if not len(ijk):
            return False
        np.add.at(self.hits, tuple(ijk.T), 1)
        cells = np.unique(ijk, axis=0)
        fresh = cells[self.hits[tuple(cells.T)] >= NEW_HITS]
        if not len(fresh):
            return False
        self.known[tuple(fresh.T)] = True
        self.new = np.concatenate([self.new, fresh])
        self.solid[tuple(fresh.T)] = True
        near = (fresh[:, None] + self.ball).reshape(-1, 3)
        near = near[self.cad.inside(near)]
        self.blocked[tuple(near.T)] = True
        return True

    def fixed(self, points):
        """지도에 넣을 점. 여러 대로 날 때는 다른 드론에 맞은 점을 뺀다 (visit_points.py)."""
        return points

    def spread(self, p, v):
        """다른 드론과 가까워지는 속도를 줄인다. 한 대로 날 때는 그대로다 (visit_points.py)."""
        return v

    def limit_vertical(self, p, vz):
        """드론 바로 위아래(반지름 0.6 m)에 물체가 있으면 멈출 수 있는 속도까지만."""
        i, j, k = self.cad.index(p)
        block = self.solid[max(i - 6, 0):i + 7, max(j - 6, 0):j + 7].any(axis=(0, 1))
        z = LOW[2] + (np.flatnonzero(block) + 0.5) * VOXEL
        for sign in (1, -1):
            gap = (z - p[2]) * sign - VOXEL / 2
            gap = gap[gap > -VOXEL]
            if len(gap):
                room = max(gap.min() - UP_DOWN_STOP, 0.0)
                allow = A_BRAKE * (-TAU + np.sqrt(TAU ** 2 + 2 * room / A_BRAKE))
                vz = min(vz, allow) if sign > 0 else max(vz, -allow)
        return vz

    def fly_to(self, goal, speed, face, shoot=False, tol=0.25):
        """goal까지 곧게 간다. 길이 막히면 Blocked."""
        yaw = float(np.degrees(np.arctan2(-face[1], face[0])))
        moved_at, moved_from = time.time(), None
        while True:
            appeared = self.look()
            p, v = self.s.motion()
            error = goal - p
            dist = np.linalg.norm(error)
            if dist < tol:
                return
            if self.c.simGetCollisionInfo(NAME).time_stamp != self.s.hit_time:
                raise RuntimeError(f"충돌: 위치 {p.round(2)}")
            if appeared and not clear_line(self.blocked, *(self.cad.index(q) for q in (p, goal))):
                raise Blocked
            if moved_from is None or np.linalg.norm(p - moved_from) > 0.2:
                moved_at, moved_from = time.time(), p
            elif time.time() - moved_at > 4:
                raise Blocked
            want = self.spread(p, limit(error / dist * min(speed, max(0.25, 0.9 * dist))))
            z = self.world[:, 2]                 # 바닥과 천장은 옆 장애물이 아니다. limit_vertical이 맡는다
            faces = nearest_faces(self.world[(z > FLOOR + 0.15) & (z < CEILING - 0.15)] - p)
            safe = safe_velocity(want[:2], v[:2], faces, D_STOP)
            cmd = np.array([*safe, self.limit_vertical(p, want[2])]) * FLIP
            self.c.moveByVelocityAsync(*map(float, cmd), 0.5, airsim.DrivetrainType.MaxDegreeOfFreedom,
                                       airsim.YawMode(False, yaw), vehicle_name=NAME)
            gap = min((d for d, _ in faces), default=np.nan)
            self.track.append((time.time(), *p, *v, gap))
            if shoot and (not self.shots or np.linalg.norm(p - self.shots[-1][0]) > 0.3):
                self.shots.append((p, face))

    def think(self, work, *args):
        """오래 걸리는 계산을 하는 동안 제자리에 멈추고 위치 추적은 계속한다."""
        self.c.hoverAsync(vehicle_name=NAME)
        job = self.helper.submit(work, *args)
        while not job.done():
            self.s.motion()
            time.sleep(0.01)
        return job.result()

    def travel(self, goal, face, speed=TRAVEL):
        """CAD와 새 물체를 피하는 길로 간다. 다른 구획이면 통로 한가운데를 지난다. 갈 수 없으면 False."""
        here, there = (int(round((x - FIRST) / PITCH)) for x in (self.s.position()[0], goal[0]))
        way = 1 if there > here else -1
        for k in range(here, there, way):
            wall = FIRST + PITCH * (k + way / 2)
            for x in (wall - way * GATE_SIDE, wall + way * GATE_SIDE):
                if not self.go(np.array([x, 0.0, GATE_Z]), face, speed, 0.12):
                    return False
        return self.go(goal, face, speed)

    def go(self, goal, face, speed, tol=0.25):
        for _ in range(8):
            path = self.think(find_path, self.cad, self.blocked, self.s.position(), goal)
            if path is None:
                return False
            try:
                for i, q in enumerate(path):
                    self.fly_to(q, speed, face, tol=tol if i == len(path) - 1 else 0.25)
                return True
            except Blocked:
                continue
        return False

    def sweep(self, start, end, face):
        """한 줄을 훑는다. 막힌 곳은 돌아가서 그 뒤부터 이어 간다. 훑지 못한 길이(m)를 돌려준다."""
        points = np.linspace(start, end, int(np.linalg.norm(end - start) / 0.2) + 1)
        step, k, missed = np.linalg.norm(points[1] - points[0]), 0, 0
        while k < len(points):
            if self.blocked[tuple(self.cad.index(points[k]))] or not self.travel(points[k], face):
                k, missed = k + 1, missed + 1
                continue
            free = k
            while free + 1 < len(points) and not self.blocked[tuple(self.cad.index(points[free + 1]))]:
                free += 1
            try:
                self.fly_to(points[free], SWEEP, face, shoot=True)
                k = free + 1
            except Blocked:
                here = np.linalg.norm(points - self.s.position(), axis=1).argmin()
                k = max(k + 1, here)
        return missed * step


def coverage(cad, n, wall, rows, shots, found):
    """벽에서 카메라에 보인 면적의 비율 (%). rows를 주면 그 높이까지만 본다."""
    cells = cad.occupied.copy()
    cells[tuple(found.T)] = True
    at = lambda p: cells[tuple(np.clip(cad.index(p), 0, np.array(cad.shape) - 1).transpose(2, 0, 1))]
    target, normal = wall_target(cad, n, wall)
    if rows:
        top = rows[-1][0][2]
        normal, target = normal[target[:, 2] < top], target[target[:, 2] < top]
    return seen(at, target, normal, shots).mean() * 100


def draw(path, cad, sweeps, track, new):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ends = np.array([p for s in sweeps for p in s[:2]])
    x0, x1 = ends[:, 0].min() - 3, ends[:, 0].max() + 3
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, b, name, cut in ((axes[0], 1, "y (m)", 5.0), (axes[1], 2, "z (m)", 0.0)):
        other = 3 - b
        k = cad.index([0, cut, cut])[other]
        flat = np.take(cad.occupied, k, axis=other)
        ax.imshow(flat.T, origin="lower", cmap="Greys", vmax=2, interpolation="nearest",
                  extent=(LOW[0], LOW[0] + flat.shape[0] * VOXEL, LOW[b], LOW[b] + flat.shape[1] * VOXEL))
        for a, e, _ in sweeps:
            ax.plot([a[0], e[0]], [a[b], e[b]], color="#9cc3f0", lw=3, zorder=2)
        if len(new):
            ax.plot(*(new[:, [0, b]].T), "s", color="#b3261e", ms=2.5, zorder=3)
        if len(track):
            ax.plot(track[:, 1], track[:, 1 + b], color="#1f5fbf", lw=1, zorder=4)
        ax.set(xlim=(x0, x1), xlabel="x (m)", ylabel=name)
        ax.set_aspect("equal")
    axes[0].set_title("Top view")
    axes[1].set_title("Side view")
    fig.suptitle("Light blue: plan from CAD, blue: flown path, red: objects not in the CAD")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("comps", nargs="+", type=int)
    ap.add_argument("--walls", default="left,front,right,back")
    ap.add_argument("--rows", type=int, help="벽마다 아래에서 몇 줄만 (시험용)")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--slam", action="store_true")
    a = ap.parse_args()
    walls = a.walls.split(",")
    if not all(1 <= n <= 8 for n in a.comps) or not all(w in WALLS for w in walls):
        sys.exit(__doc__)
    cad = CadMap()
    plan = [(n, w, wall_sweeps(cad, n, w)[:a.rows]) for n in a.comps for w in walls]
    sweeps = [s for _, _, rows in plan for s in rows]
    length = sum(np.linalg.norm(e - b) for b, e, _ in sweeps)
    print(f"계획: 벽 {len(plan)}개, {len(sweeps)}줄, 점검 길이 {length:.0f} m, 한 화면 {footprint().round(2)} m")
    out = ROOT / "results" / "inspection" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    if a.plan:
        draw(out / "plan.png", cad, sweeps, [], [])
        return print("그림 저장:", out / "plan.png")

    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    check_map(c)
    c.enableApiControl(True, NAME)
    c.armDisarm(True, NAME)
    if c.getMultirotorState(NAME).landed_state == airsim.LandedState.Landed:
        c.takeoffAsync(vehicle_name=NAME).join()
    if a.slam:
        from src.localization.online import SlamScanner
        c.hoverAsync(vehicle_name=NAME).join()
    pilot, lines, began, stopped = Pilot(c, cad, SlamScanner(c) if a.slam else Scanner(c)), [], time.time(), ""
    done = []
    try:
        for n, wall, rows in plan:
            first, t = len(pilot.shots), time.time()
            missed = sum(pilot.sweep(*row) for row in rows)
            done.append((n, wall, rows, pilot.shots[first:], pilot.new.copy(), missed, time.time() - t))
            print(f"구획 {n} {wall} 끝", flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        stopped = f"중단: {e or '사용자가 멈춤'}"
        print(stopped)
    finally:
        c.hoverAsync(vehicle_name=NAME)
        flight = time.time() - began
        pilot.s.close()
        folder = new_folder()
        pilot.s.save(folder / "comp_0.npz", 0)
        merge(folder)
    for n, wall, rows, shots, found, missed, took in done:       # 오래 걸리는 점검률 계산은 비행이 끝난 뒤에
        rate = coverage(cad, n, wall, rows if a.rows else None, shots, found)
        lines.append(f"구획 {n} {wall:5s}  점검률 {rate:5.1f}%   막혀서 못 훑은 길이 {missed:4.1f} m   {took:4.0f}초")
        print(lines[-1], flush=True)
    track, new = np.array(pilot.track), pilot.new * VOXEL + LOW + VOXEL / 2
    if len(track):
        track[:, 0] -= track[0, 0]
        np.savetxt(out / "track.csv", track, delimiter=",", fmt="%.3f", comments="",
                   header="time_s,x,y,z,vx,vy,vz,nearest_m")
        lines.append(f"비행 {flight:.0f}초, 가장 가까웠던 거리 {np.nanmin(track[:, 7]):.2f} m, "
                     f"CAD에 없는 칸 {len(new)}개, {stopped or '충돌 없음'}")
        print(lines[-1])
    if a.slam:
        lines.append(pilot.s.report())
        print(lines[-1])
        np.savetxt(out / "slam_error.csv", pilot.s.errors[::20], delimiter=",", fmt="%.4f", comments="", header="ex,ey,ez,evx,evy,evz")
    np.savetxt(out / "new_objects.csv", new, delimiter=",", fmt="%.2f", header="x,y,z", comments="")
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    draw(out / "path.png", cad, sweeps, track, new)
    print("결과:", out, "\n스캔:", folder, "\n착륙 중...")
    c.landAsync(timeout_sec=40, vehicle_name=NAME).join()
    c.armDisarm(False, NAME)
    c.enableApiControl(False, NAME)


if __name__ == "__main__":
    main()
