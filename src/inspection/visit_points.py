"""미리 정한 지점들을 스스로 찾아다닌다. 설계도(CAD)가 있다고 보고, NTNU_BallastTank_Complex 맵에서 플레이를 누른 뒤 실행.

  python -m src.inspection.visit_points --plan        비행하지 않고, 지점과 설계도로 찾은 길만 그린다
  python -m src.inspection.visit_points               model/points.csv의 지점을 적힌 순서대로 간다
  python -m src.inspection.visit_points --points 내파일.csv --near     가까운 지점부터 간다
  python -m src.inspection.visit_points --region 1 2  CAD로 정한 점검할 곳(src.planning.spots)에서 1, 2번 영역을 돈다.
                                                     날면서 복셀맵을 만들고 그 표면 1 m 앞에서 벽을 보고 멈춘다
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
import os
import sys
import time
from pathlib import Path
import airsim
import numpy as np
from src.allocation.visits import read_points
from src.control.apf import A_BRAKE, TAU
from src.control.avoid import nearest_faces, safe_velocity
from src.control.reference_action import D0, ETA, F_MAX, RHO_MIN
from src.inspection.auto_inspect import CEILING, D_STOP, FLOOR, GATE_SIDE, GATE_Z, Blocked, Pilot
from src.inspection.voxel_stop import Marks
from src.learning.fly import Drone, ease, load
from src.learning.tank_env import DT, TURN_MAX
from src.mapping.live_voxels import LiveSurface
from src.planning.cad import FIRST, LOW, PITCH, VOXEL, CadMap, clear_line, find_path
from src.sensors.scanner import CLIMB, FLIP, NAME, Scanner, check_map, limit

ROOT = Path(__file__).resolve().parents[2]
STOP, SETTLE, STRAY = 1.0, 15.0, 0.6      # 점검할 때 표면까지의 거리 (m), 맞추는 제한 시간 (s), 계획한 자리에서 벗어나도 되는 거리 (m)
TIGHT = 0.75                             # 길이 없을 때 새 물체와의 여유를 0.95 m에서 여기까지 줄인다. 안전장치의 0.7 m보다 크다
TOP, REACH, HOLD = 1.0, 0.25, 2.0        # 최고 속도 (m/s), 도착으로 보는 거리 (m), 지점에 머무는 시간 (s)
START = np.array([FIRST, 0.0, 3.0])      # --plan에서 출발로 보는 곳
APART, NOTICE = 1.8, 6.0                 # brake: 두 드론 중심 사이의 최소 거리, 서로 조심하기 시작하는 거리 (m). 드론 폭은 1.0 m
PEER = 0.8                               # 다른 드론을 이 반지름의 장애물로 본다 (m). 드론 반지름 0.5 + 여유 0.3
PEER_RULE = os.environ.get("PEER_RULE", "potential")
PORT = int(os.environ.get("AIRSIM_PORT", 41451))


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


class Team:
    """두 드론이 서로 알려 주는 것: 위치와 속도, 통로를 누가 쓰는지. spots와 owner는 두 프로그램이 함께 보는 메모리다."""
    def __init__(self, me, spots, owner):
        self.me, self.spots, self.owner, self.held, self.through = me, spots, owner, None, False

    @staticmethod
    def gate(p):
        """점 p에서 가장 가까운 통로 번호 (0: 1번과 2번 구획 사이)"""
        return int(round((p[0] - FIRST) / PITCH - 0.5))

    def tell(self, p, v):
        with self.spots.get_lock():
            self.spots[self.me * 7:self.me * 7 + 7] = [*map(float, p), *map(float, v), 1.0]
        if self.through and abs(p[0] - (FIRST + PITCH * (self.held + 0.5))) > 2:       # 통로 앞을 벗어났으면 놓는다
            self.drop()

    def peer(self):
        with self.spots.get_lock():
            s = np.array(self.spots[(1 - self.me) * 7:(1 - self.me) * 7 + 7])
        return (s[:3], s[3:6]) if s[6] else None

    def take(self, gate):
        with self.owner.get_lock():
            if self.owner[gate] not in (-1, self.me):
                return False
            self.owner[gate] = self.me
        if self.held not in (None, gate):
            self.drop()
        self.held, self.through = gate, False
        return True

    def passed(self):
        self.through = True

    def drop(self):
        if self.held is not None:
            with self.owner.get_lock():
                self.owner[self.held] = -1
        self.held, self.through = None, False


class Visitor(Pilot):
    def __init__(self, c, cad, policy, marks, team=None, live=None):
        super().__init__(c, cad, Scanner(c))
        self.live, self.mapped = live, (np.full(3, np.inf), 0.0)      # live: 날면서 만드는 복셀맵 (LiveSurface)
        self.policy, self.marks, self.body, self.team, self.waited, self.speed = policy, marks, Drone(c), team, 0.0, np.zeros(3)
        self.body.s.read = lambda: None                  # 라이다는 look()에서 한 번만 읽는다
        self.wide, self.tight = self.blocked, self.blocked.copy()
        r = int(APART / VOXEL)
        ball = np.argwhere(np.ones((2 * r + 1,) * 3)) - r
        self.peer_ball = ball[np.linalg.norm(ball, axis=1) * VOXEL < APART]
        self.near_ball = self.ball[np.linalg.norm(self.ball, axis=1) * VOXEL < TIGHT]
        self.fails, self.flown, self.gate, self.replans = 0, dict(policy=0.0, gate=0.0, rule=0.0), False, 0

    def fixed(self, points):
        peer = self.team and self.team.peer()
        return points if peer is None else points[np.linalg.norm(points - peer[0], axis=1) > 0.9]

    def spread(self, p, v):
        """다른 드론도 장애물로 보고, 벽과 같은 속도 포텐셜로 밀어낸다 (reference_action.py의 potential).
        v에는 벽 앞에서 쓰는 내 속도 대신, 두 드론이 서로 다가가는 상대 속도를 넣는다. 정면으로 마주 오면 힘이 맞서
        멈출 수 있어서, 밀릴 때 서로 오른쪽으로 비키는 속도를 조금 더한다.
        PEER_RULE  potential (기본) | static: 속도항을 뺀 것 | brake: 포텐셜 대신 둘이 함께 멈출 수 있는 속도로 줄이기 (비교용)
        """
        peer = self.team and self.team.peer()
        if peer is None:
            return v
        off = peer[0] - p
        d = max(np.linalg.norm(off), 0.01)
        if d > NOTICE:
            return v
        n = off / d
        if PEER_RULE != "brake":
            closing = max((self.speed - peer[1]) @ n, 0.0) if PEER_RULE == "potential" else 0.0
            rho = max(d - PEER - (closing * TAU + closing ** 2 / (2 * A_BRAKE)), RHO_MIN)
            push = min(ETA * (1 / rho - 1 / D0) / rho ** 2, F_MAX) if rho < D0 else 0.0
            return self.clear_of_map(p, limit(v - push * n + min(push, 0.3) * np.array([n[1], -n[0], 0.0]))) if push else v
        room = max(d - APART, 0.0) / 2                   # 남은 거리를 둘이 반씩 쓴다
        allow = A_BRAKE * (-TAU + np.sqrt(TAU ** 2 + 2 * room / A_BRAKE)) - min(max(APART - d, 0.0), 0.3)
        over = v @ n - allow
        if over <= 0:
            return v
        return self.clear_of_map(p, v - over * n + (0.3 * np.array([n[1], -n[0], 0.0]) if over > 0.1 and d < APART + 1 else 0.0))

    def clear_of_map(self, p, v):
        """밀린 속도로 1초 안에 닿을 곳이 지도에서 막혀 있으면 그 성분을 뺀다. 라이다는 위아래 15도만 봐서, 옆 아래의 보강재를 못 본다."""
        ahead = (1.0,) if self.tight[tuple(self.cad.index(p))] else (0.3, 0.6, 1.0)      # 이미 여유 거리 안이면 빠져나가는 쪽만 허용한다
        def free(u):
            ijk = self.cad.index(p + np.outer(ahead, u))
            return self.cad.inside(ijk).all() and not self.tight[tuple(ijk.T)].any()
        x, y, z = v
        return next((u for u in map(np.array, ((x, y, z), (x, y, 0.0), (x, 0.0, z), (0.0, y, z), (x, 0.0, 0.0), (0.0, y, 0.0), (0.0, 0.0, z))) if free(u)), v * 0)

    def think(self, work, *args):
        """길을 찾을 때 가까이 있는 다른 드론을 막힌 곳으로 본다. 그 때문에 길이 없으면 비킬 때까지 기다린다."""
        if self.team is None or work is not find_path:
            return super().think(work, *args)
        cad, blocked, start, goal = args
        for _ in range(15):
            peer, now = self.team.peer(), blocked
            if peer is not None and np.linalg.norm(peer[0] - start) < NOTICE:
                cells = cad.index(peer[0]) + self.peer_ball
                now = blocked.copy()
                now[tuple(cells[cad.inside(cells)].T)] = True
            path = super().think(work, cad, now, start, goal)
            if path is not None or now is blocked:
                return path
            self.stay(start, 2.0)
            start = self.s.position()
        return None

    def look(self):
        if self.team:
            p, self.speed = self.s.motion()
            self.team.tell(p, self.speed)
        known, now, self.blocked = len(self.new), self.blocked, self.wide
        appeared = super().look()                        # 새 물체를 넓은 여유로 wide에 넣는다
        self.blocked = now
        if self.live and len(self.world):                # 0.4 m 움직였거나 1초가 지날 때마다 한 장씩 쌓는다
            at, when = self.mapped
            if np.linalg.norm(self.eye - at) > 0.4 or time.time() - when > 1:
                self.mapped = self.eye, time.time()
                self.live.put(self.eye, self.fixed(self.world))
        if appeared:
            near = (self.new[known:][:, None] + self.near_ball).reshape(-1, 3)
            self.tight[tuple(near[self.cad.inside(near)].T)] = True
        return appeared

    def go(self, goal, face, speed, tol=REACH):
        """넓은 여유로 길을 찾고, 없으면 좁은 여유로 한 번 더 찾는다. 그 사이에 새 물체를 찾았으면 다시 한다 (4번까지)."""
        for _ in range(4):
            known = len(self.new)
            for self.blocked in (self.wide, self.tight):
                if super().go(goal, face, speed, tol):
                    self.blocked = self.wide
                    return True
            self.blocked = self.wide
            if len(self.new) == known:
                break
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
            want = self.spread(b.p, np.r_[want, climb])
            climb = self.limit_vertical(b.p, float(np.clip(want[2], -CLIMB, CLIMB)))
            want = want[:2]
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
            if self.team and i % 2 == 0 and not self.ask(q):
                self.gate = False
                return "통로를 다른 드론이 막음"
            if not self.go(q, face, TOP, 0.12):
                self.gate = False
                return "통로 막힘"
            if self.team and i % 2 == 1:
                self.team.passed()
        self.gate, self.fails = False, 0
        if self.tight[tuple(self.cad.index(goal))]:
            return "지점이 물체에 막힘"
        if not self.go(goal, face, TOP):
            return "지점이 물체에 막힘" if self.tight[tuple(self.cad.index(goal))] else "길 없음"
        return "도착"

    def beside(self, goal, way, most=1.0):
        """물체에 막힌 자리를 벽을 따라 옆이나 위아래로 옮긴다. 설 수 있는 가장 가까운 칸. most 안에 없으면 None"""
        n, side = int(most / VOXEL), np.array([-way[1], way[0], 0.0])
        moves = [i * VOXEL * side + np.array([0.0, 0.0, k * VOXEL]) for i in range(-n, n + 1) for k in range(-n, n + 1)]
        for move in sorted(moves, key=np.linalg.norm):
            q = goal + move
            cell = self.cad.index(q)
            if np.linalg.norm(move) <= most and self.cad.inside(cell) and not self.wide[tuple(cell)]:
                return q
        return None

    def ask(self, front):
        """통로를 맡는다. 다른 드론이 쓰고 있으면 구획 옆쪽으로 비켜서 기다린다."""
        gate, began, aside = Team.gate(front), time.time(), False
        while not self.team.take(gate):
            here = self.s.position()
            if not aside:                                # 통로 앞을 비운다. 앞에서 지나온 통로도 놓는다
                aside = True
                if abs(here[1]) < 1.8:
                    self.go(np.array([FIRST + PITCH * comp_of(here[0]), 2.0 if NAME == "Drone1" else -2.0, GATE_Z]), np.array([1.0, 0.0]), TOP)
                    here = self.s.position()
                self.team.drop()
            self.stay(here, 0.5)
            if time.time() - began > 120:
                return False
        self.waited += time.time() - began if aside else 0
        return True

    def stay(self, goal, seconds):
        """그 자리에 머문다. 반환: 잴 때마다의 벗어난 거리 (m)"""
        out, end = [], time.time() + seconds
        while time.time() < end:
            p, v = self.s.motion()
            u = np.clip(0.8 * (goal - p) - 0.3 * v, -0.3, 0.3)
            if self.team:
                self.look()
                z = self.world[:, 2]
                faces = nearest_faces(self.world[(z > FLOOR + 0.15) & (z < CEILING - 0.15)] - p) if len(z) else []
                u = self.spread(p, u)
                u = np.r_[safe_velocity(u[:2], v[:2], faces, D_STOP), self.limit_vertical(p, u[2])]
                self.track.append((time.time(), *p, *v, min((d for d, _ in faces), default=np.nan)))
            self.c.moveByVelocityAsync(*map(float, u * FLIP), 0.5, vehicle_name=NAME)
            out.append(np.linalg.norm(goal - p))
            time.sleep(0.05)
        return out

    def inspect(self, goal, way):
        """벽을 바라보고, 날면서 만든 복셀맵의 표면까지 1 m가 되게 맞춰 머문다. 표면이 아직 지도에 없으면 맞추지 않는다.
        반환: (맞췄는지, 머문 동안 복셀 표면까지 평균 거리, 머문 동안의 위치들)"""
        way3, began, calm, held = np.r_[way, 0.0], time.time(), None, []
        while time.time() - began < SETTLE:
            tick = time.time()
            self.look()
            b = self.body
            b.points = self.world
            b.sense()
            self.marks.path(b.p)
            if self.c.simGetCollisionInfo(NAME).time_stamp != self.s.hit_time:
                raise RuntimeError(f"충돌: 위치 {b.p.round(2)}")
            p, v = self.s.motion()
            d, off = self.live.ahead(p, way), goal - p
            planned = off @ way3
            move = 0.0 if d is None else float(np.clip(d - STOP, planned - STRAY, planned + STRAY))      # 계획한 자리에서 멀리 가지 않는다
            turn = (np.arctan2(way[1], way[0]) - b.yaw + np.pi) % (2 * np.pi) - np.pi
            want = 0.8 * (off - planned * way3) + 0.8 * move * way3 - 0.3 * v
            want = self.spread(p, want / max(np.linalg.norm(want[:2]) / 0.3, abs(want[2]) / CLIMB, 1))
            z = self.world[:, 2]
            faces = nearest_faces(self.world[(z > FLOOR + 0.15) & (z < CEILING - 0.15)] - p)
            safe = np.r_[safe_velocity(want[:2], v[:2], faces, D_STOP), self.limit_vertical(p, want[2])]
            self.c.moveByVelocityAsync(*map(float, safe * FLIP), 0.4, airsim.DrivetrainType.MaxDegreeOfFreedom,
                                       airsim.YawMode(True, float(-np.degrees(np.clip(1.5 * turn, -1, 1)))), vehicle_name=NAME)
            self.track.append((tick, *p, *v, min((x for x, _ in faces), default=np.nan)))
            aside = np.linalg.norm(off - planned * way3)
            still = d is not None and abs(d - STOP) < 0.08 and aside < 0.2 and abs(turn) < 0.1 and np.linalg.norm(v) < 0.12
            if still or calm:
                calm = calm or tick
                held.append((*p, np.nan if d is None else d))
                if tick - calm > HOLD:
                    break
            time.sleep(max(DT - (time.time() - tick), 0))
        h = np.array(held).reshape(-1, 4)
        return bool(calm and time.time() - calm > HOLD), float(np.nanmean(h[:, 3])) if len(h) else float("nan"), h[:, :3]

    def hold(self, goal):
        """지점에 머물며 벗어난 거리(m)를 잰다."""
        out = self.stay(goal, HOLD)
        return float(np.mean(out[len(out) // 2:]))


def read_spots(path, regions):
    """CAD로 정한 점검할 곳. 반환: [(이름, 위치)], 이름 -> 벽을 보는 방향"""
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["region"]) in regions]
    return [(r["name"], np.array([float(r[k]) for k in "xyz"])) for r in rows], {r["name"]: np.array([float(r["wx"]), float(r["wy"])]) for r in rows}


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


def tour(drone, points):
    """지점들을 순서대로 들른다. 반환: 지점마다 (이름, 결과, 걸린 시간, 벗어난 거리), 중단한 이유"""
    rows, stopped = [], ""
    try:
        for k, (name, p) in enumerate(points):
            t = time.time()
            drone.marks.goal(k, Marks.ORANGE)
            end, moved = drone.visit(p), 0.0
            if end == "지점이 물체에 막힘" and drone.live:
                q = drone.beside(p, drone.ways[name])
                if q is not None and drone.visit(q) == "도착":
                    end, moved, p = "도착", np.linalg.norm(q - p), q
            off = None
            if end == "도착" and drone.live:             # 점검: 날면서 만든 복셀맵의 표면 1 m 앞에 맞춘다
                done, off, where = drone.inspect(p, drone.ways[name])
                drone.held[name] = where
                end = "1 m를 맞추지 못함" if not done else "도착"
                drone.moved[name] = moved
            elif end == "도착":
                off = drone.hold(p)
            if end == "도착":
                drone.marks.goal(k, Marks.GREEN)
            rows.append((name, end, time.time() - t, off))
            print(f"{NAME} {k + 1:2d}. {name:14s} {end}  {rows[-1][2]:.0f}초" + (f"  {'표면까지' if drone.live else '지점에서'} {off * 100:.0f} cm" if off is not None else ""), flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        stopped = str(e) or "사용자가 멈춤"
        rows.append((points[len(rows)][0], "충돌" if stopped.startswith("충돌") else "멈춤", time.time() - t, None))
        print(NAME, "중단:", stopped, flush=True)
    finally:
        drone.c.hoverAsync(vehicle_name=NAME)
    return rows + [(n, "가지 못함", 0.0, None) for n, _ in points[len(rows):]], stopped


def check_live(drone, spots):
    """날면서 만든 복셀맵을 저장하고, 멈춘 자리에서 실제 표면까지의 거리를 채점한다. 실제 표면(CAD + 넣은 물체)은 채점에만 쓴다."""
    from src.inspection.voxel_stop import real_surface
    live = drone.live
    live.jobs.join()
    if live.error:
        return [f"- **복셀맵 계산이 멈춤**: {live.error}"]
    folder = ROOT / "data" / "live_maps" / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    np.savez_compressed(folder / "tsdf_map.npz", total=live.map.total, weight=live.map.weight, hits=live.map.hits, state=live.state,
                        origin=live.low, voxel=live.voxel)
    text = [f"- 날면서 만든 복셀맵: 스캔 {live.map.count}장, 한 장 계산에 평균 {np.mean(live.took) * 1000:.0f} ms, 밀려서 버린 스캔 {live.missed}장 ({folder.relative_to(ROOT)})"]
    text += [f"- 물체에 막혀 옮겨서 점검한 곳: " + ", ".join(f"{n} ({m:.1f} m)" for n, m in drone.moved.items() if m)] if any(drone.moved.values()) else []
    real, gaps = {}, []
    for name, where in drone.held.items():
        if not len(where):
            continue
        comp, way, p = int(name.split("-")[0]), drone.ways[name], where.mean(0)
        if comp not in real:
            q = real_surface(comp)
            real[comp] = q[(q[:, 2] > 0.2) & (q[:, 2] < 9.75)]       # LiveSurface.ahead와 같은 범위
        to = real[comp] - p
        front, side = to[:, :2] @ way, np.abs(to[:, :2] @ np.array([-way[1], way[0]]))
        ok = (side < 0.45) & (np.abs(to[:, 2]) < 1.05) & (front > 0)
        if ok.any():
            gaps.append(front[ok].min())
    if gaps:
        g = np.array(gaps)
        text.append(f"- 멈춘 자리에서 **실제 표면까지**: 평균 {g.mean():.2f} m (최소 {g.min():.2f}, 최대 {g.max():.2f}), 1 m ± 0.1 m 안 {(np.abs(g - 1) <= 0.1).sum()}/{len(g)}곳")
    return text + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=str(ROOT / "model" / "points.csv"))
    ap.add_argument("--region", type=int, nargs="+", help="CAD로 정한 점검할 곳의 영역 번호")
    ap.add_argument("--spots", default=str(ROOT / "results" / "spots" / "all.csv"))
    ap.add_argument("--near", action="store_true", help="적힌 순서 대신 가까운 지점부터")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--rule", action="store_true")
    ap.add_argument("--policy", default="td3_potential_1")
    ap.add_argument("--nets", default="slow")
    a = ap.parse_args()
    points, ways = read_spots(a.spots, a.region) if a.region else (read_points(a.points), {})
    if not points:
        sys.exit("그 번호의 영역이 없습니다.")
    cad = CadMap()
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
    drone = Visitor(c, cad, None if a.rule else load(a.policy, a.nets), Marks(c, [(p, np.array([0, 0, -0.3])) for _, p in points]),
                    live=LiveSurface() if a.region else None)
    drone.ways, drone.held, drone.moved = ways, {}, {}
    began = time.time()
    rows, stopped = tour(drone, points)
    took = time.time() - began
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
            f"| 순서 | 지점 | 결과 | 시간 | 머문 동안 {'복셀 표면까지의 거리' if a.region else '지점과의 거리'} |", "|---|---|---|---|---|"]
    text += [f"| {k + 1} | {n} | {e} | {t:.0f}초 | {'' if o is None else f'{o * 100:.0f} cm'} |" for k, (n, e, t, o) in enumerate(rows)]
    if a.region:
        text[6:6] = check_live(drone, a.spots)
    (out / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    draw(out / "path.png", cad, points, lines, track, drone.new * VOXEL + LOW + VOXEL / 2, [r[1] for r in rows])
    print("\n".join(text), "\n결과:", out, "\n착륙 중...")
    c.landAsync(timeout_sec=40, vehicle_name=NAME).join()
    c.armDisarm(False, NAME)
    c.enableApiControl(False, NAME)


if __name__ == "__main__":
    main()
