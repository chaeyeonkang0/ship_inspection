"""AirSim 안에서 TD3를 학습한다. NTNU_BallastTank_Complex 맵에서 플레이를 누른 뒤 PyTorch 환경에서 실행.

  python -m src.learning.air_train --episodes 1000           이어서 학습한다. 멈췄다가 다시 실행해도 된다
  python -m src.learning.air_train --fly potential --count 10    학습 없이 a*만으로 난다 (potential | potential_static | distance)
  python -m src.learning.air_train --test                    지금까지 학습한 정책을 1번 구획에서 채점만 한다

출발점과 목표점은 SLAM으로 만든 복셀맵에서 뽑는다. 모두 복셀 표면에서 1 m 떨어진 자리다. 비행 중에는 지도가 아니라 라이다로 피한다.
2D에서 학습한 정책(--start, 기본 td3_potential_1)에서 시작해 상하 움직임을 더한다.
a*는 논문처럼 보상에만 쓴다. a*를 직접 따라 하는 항(--follow)은 논문에 없어서 기본으로 끈다.
  행동 3개: 전진, 회전, 상하        관측: 2D의 45개 + 목표까지 높이 차, 상하 속도, 위와 아래의 빈 거리, 직전 상하 행동
  보상: 기준 논문과 같은 1 - sum((a - a*)^2) (-1.5~1), 도착 +2, 충돌 -2.  a*는 속도를 넣은 포텐셜(potential)
학습은 2~8번 구획, 채점은 학습에 쓰지 않은 1번 구획의 같은 목표 20곳에서 한다. 안전장치는 쓰지 않는다.
위치와 속도는 시뮬레이터 참값이고, 물체의 위치는 라이다와 아래 카메라로만 본다.
결과: results/learning_air/<이름>.json, 신경망과 경험은 data/learning_air/
"""
import argparse
import copy
import json
import time
from collections import deque
from pathlib import Path
import airsim
import numpy as np
import torch
from src.control.avoid import nearest_faces
from src.control.reference_action import REFERENCES, vertical_reference
from src.inspection.voxel_stop import stops
from src.learning.fly import REACH, ROOT, Drone, ease
from src.learning.tank_env import DT, OBS, SIGHT, TURN_MAX, wrap
from src.learning.train import BATCH, NOISE, Learner, net, stay_awake
from src.mapping.distance_map import OCCUPIED, VoxelSurface, covering_map
from src.sensors.depth import UNDER, DepthAltimeter
from src.sensors.scanner import CLIMB, FLIP, NAME, check_map

TOP, LIMIT = 1.0, 25.0                   # 최고 속도 (m/s), 목표 하나의 제한 시간 (s)
RISE, SPOTS = 2.0, 80                    # 한 번에 바뀌는 높이의 최댓값 (m), 구획마다 복셀맵에서 뽑는 자리 수
INPUTS, ACTIONS = OBS + 5, 3
WARMUP, UPDATES = 30, 2                  # 처음 이만큼의 비행은 critic만 배운다. 경험 하나마다 갱신 횟수 (첫 학습은 4번)
FOLLOW = 0.0                             # a*를 직접 따라 하는 항의 크기. 0이면 논문의 TD3
MOVE = 10                                # 이만큼 날 때마다 다른 구획으로 옮긴다
MEMORY = 200_000
SHAPES = dict(o=INPUTS, a=ACTIONS, r=0, o2=INPUTS, done=0, advice=ACTIONS)
OUT, NETS = (ROOT / top / "learning_air" for top in ("results", "data"))


class Places:
    """복셀맵에서 고른 자리들. 모두 복셀 표면에서 1 m 떨어진 곳이고, 출발점과 목표점으로 쓴다."""
    def __init__(self, surface, comps, seed):
        self.rng = np.random.default_rng(seed)
        self.spots = {n: np.array([p for p, _ in stops(surface, n, SPOTS, seed + n, gap=0.6)]) for n in comps}

    def pick(self, comp, near=None):
        p = self.spots[comp]
        if near is not None:                     # 수평으로 2 m 넘게, 높이는 RISE 안에서
            ok = (np.linalg.norm(p[:, :2] - near[:2], axis=1) > 2) & (np.abs(p[:, 2] - near[2]) < RISE)
            p = p[ok] if ok.any() else p
        return p[self.rng.integers(len(p))].copy()


class Pilot(Drone):
    reference = "potential"                  # a*의 종류

    def __init__(self, c):
        super().__init__(c)
        self.altimeter = DepthAltimeter()
        self.recent, self.below, self.old = deque(maxlen=25), deque(maxlen=5), None
        self.last = np.zeros(3)

    def sense(self):
        super().sense()
        self.climb = -self.c.getMultirotorState(NAME).kinematics_estimated.linear_velocity.z_val
        if self.points is not self.old:          # 새 스캔. 라이다는 위아래 15도만 보므로 지나온 스캔으로 위아래를 안다
            self.old = self.points
            self.recent.append(self.points[np.linalg.norm(self.points - self.p, axis=1) < 4])
        self.below.append(self.altimeter.check().under + UNDER)
        p = np.concatenate(self.recent) - self.p if self.recent else np.zeros((0, 3))
        z = p[np.hypot(p[:, 0], p[:, 1]) < 0.7, 2]
        self.up = min(z[z > 0.25].min(initial=SIGHT), SIGHT)
        self.down = min((-z[z < -0.25]).min(initial=SIGHT), float(np.median(self.below)), SIGHT)

    def aim(self, goal):
        to = goal - self.p
        return wrap(np.arctan2(to[1], to[0]) - self.yaw), np.hypot(*to[:2]), to[2]

    def there(self, goal):
        _, dist, dz = self.aim(goal)
        return dist < REACH and abs(dz) < REACH

    def observe(self, goal):
        angle, dist, dz = self.aim(goal)
        return np.r_[self.rays() / SIGHT, np.sin(angle), np.cos(angle), min(dist, 5) / 5, self.body_speed() / 2,
                     self.spin / TURN_MAX, TOP / 2, self.last[:2],
                     np.clip(dz / 2, -1, 1), self.climb / CLIMB, self.up / SIGHT, self.down / SIGHT, self.last[2]].astype(np.float32)

    def advice(self, goal):
        """참조 행동 a*. 라이다가 본 면으로 계산한다."""
        angle, dist, dz = self.aim(goal)
        faces = nearest_faces(self.near)
        d = np.array([[f[0] for f in faces] or [9.0]])
        side = np.array([[wrap(np.arctan2(f[1][1], f[1][0]) - self.yaw) for f in faces] or [0.0]])
        a = ease(REFERENCES[self.reference](np.array([angle]), d, side, self.body_speed()[None], np.array([TOP]))[0], dist, TOP)
        if dist < 0.8 * REACH and d.min() > 1:   # 목표의 바로 위나 아래: 제자리에서 높이만 맞춘다
            a = np.zeros(2)
        if self.reference == "distance":         # 논문 식 9: 상하는 장애물을 보지 않는다
            return np.r_[a, np.clip(2 * dz, -1, 1)]
        return np.r_[a, vertical_reference(dz, self.up, self.down, self.climb, moving=self.reference != "potential_static")]

    def fly(self, a):
        v = np.r_[a[0] * TOP * np.cos(self.yaw), a[0] * TOP * np.sin(self.yaw), a[2] * CLIMB]
        self.c.moveByVelocityAsync(*map(float, v * FLIP), 0.4, airsim.DrivetrainType.MaxDegreeOfFreedom,
                                   airsim.YawMode(True, float(-np.degrees(a[1] * TURN_MAX))), vehicle_name=NAME)
        self.last = np.array(a, float)

    def crashed(self):
        return self.c.simGetCollisionInfo(NAME).time_stamp != self.hit

    def start(self, places, comp):
        """그 구획의 무작위 위치에 세운다. 뒤집혀서 서지 못하면 시뮬레이터의 드론을 초기화하고 다시 한다."""
        for _ in range(4):
            at = places.pick(comp)
            try:
                self.put(at[:2], at[2])
            except SystemExit:
                self.c.reset()
                self.c.enableApiControl(True, NAME)
                self.c.armDisarm(True, NAME)
                self.c.takeoffAsync(vehicle_name=NAME).join()
                continue
            self.recent.clear(), self.below.clear()
            self.last = np.zeros(3)
            self.sense()
            return
        raise SystemExit("드론을 출발 위치에 세우지 못했습니다. 플레이를 다시 누르고 실행하세요.")


def grow(start, follow=0.0):
    """2D 정책에서 시작하는 Learner. 새 관측의 가중치와 상하 행동은 0에서 시작한다."""
    me = Learner("td3", follow)
    old = torch.load(ROOT / "data" / "learning_slow" / f"{start}.pt", weights_only=True)
    me.actor = net(INPUTS, ACTIONS, torch.nn.Tanh())
    new = me.actor.state_dict()
    for k, v in old.items():
        new[k] = torch.zeros_like(new[k]) if k.startswith(("0.weight", "4.")) else v.clone()
        new[k][tuple(slice(n) for n in v.shape)] = v
    me.actor.load_state_dict(new)
    me.critics = torch.nn.ModuleList([net(INPUTS + ACTIONS, 1) for _ in range(2)])
    me.actor_old, me.critics_old = copy.deepcopy(me.actor), copy.deepcopy(me.critics)
    me.opt_a, me.opt_c = torch.optim.Adam(me.actor.parameters(), 1e-4), torch.optim.Adam(me.critics.parameters(), 3e-4)
    return me


def trip(drone, goal, act, each=None):
    """목표 하나로 난다. each(관측, 행동, a*, 끝) 는 한 걸음마다 불린다. 반환: (끝난 이유, 걸린 시간, 가장 가까웠던 거리, 경로)"""
    began, track = time.time(), []
    while True:
        tick = time.time()
        drone.sense()
        track.append((tick - began, *drone.p, drone.gap))
        end = "충돌" if drone.crashed() else "도착" if drone.there(goal) else "시간 초과" if tick - began > LIMIT else None
        obs, best = drone.observe(goal), drone.advice(goal)
        a = None if end else np.clip(act(obs, best), -1, 1)
        if not end:
            drone.fly(a)
        if each:
            each(obs, a, best, end, tick)
        if end:
            t = np.array(track)
            return end, t[-1, 0], float(t[:, 4].min()), t
        time.sleep(max(DT - (time.time() - tick), 0))


def test(drone, act, surface, count=20, seed=0, draw=None):
    """학습에 쓰지 않은 1번 구획의 같은 목표들. 잡음 없이 난다."""
    places, out = Places(surface, [1], 1000 + seed), []
    drone.start(places, 1)
    goals = [places.pick(1)]
    while len(goals) < count:
        goals.append(places.pick(1, goals[-1]))
    for goal in goals:
        out.append((*trip(drone, goal, act), goal))
        if out[-1][0] == "충돌":
            drone.start(places, 1)
    ends = [o[0] for o in out]
    took = [o[1] for o in out if o[0] == "도착"]
    if draw:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        cells = surface.low + (np.argwhere(surface.state[:108] == OCCUPIED) + 0.5) * surface.voxel
        for ax, b, name in ((axes[0], 1, "y (m)"), (axes[1], 2, "z (m)")):
            c = cells[(cells[:, 2] > 1) & (cells[:, 2] < 8.5)] if b == 1 else cells[np.abs(cells[:, 1]) < 4]
            ax.plot(c[:, 0], c[:, b], ".", color="#c4c4c4", ms=1)
            for end, _, _, t, g in out:
                ax.plot(t[:, 1], t[:, 1 + b], color={"도착": "#257de0", "충돌": "#d62728"}.get(end, "#f47230"), lw=1.3)
                ax.plot(g[0], g[b], "o", color="#00a37a", ms=5)
            ax.set(xlabel="x (m)", ylabel=name, aspect="equal")
        axes[0].set_title("Top view"), axes[1].set_title("Side view")
        fig.text(0.5, 0.01, "blue: arrived, orange: timed out, red: crashed, green: goals 1 m from the voxel surface, gray: voxels", ha="center", fontsize=8)
        fig.savefig(draw, dpi=110)
        plt.close(fig)
    return dict(goals=count, arrive=ends.count("도착"), crash=ends.count("충돌"), late=ends.count("시간 초과"),
                time=float(np.mean(took)) if took else None, nearest=min(o[2] for o in out),
                flights=[dict(goal=np.round(o[4], 2).tolist(), end=o[0], time=round(o[1], 1), nearest=round(o[2], 2), last=np.round(o[3][-1, 1:4], 2).tolist()) for o in out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--start", default="td3_potential_1")
    ap.add_argument("--name", default="td3")
    ap.add_argument("--follow", type=float, default=FOLLOW, help="a*를 직접 따라 하는 항의 크기. 0이면 논문의 TD3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", type=int, default=100, help="이만큼 날 때마다 1번 구획에서 채점. 가장 좋은 정책은 <이름>_best.pt로 남긴다")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--fly", choices=("potential", "potential_static", "distance"), help="학습 없이 이 a*만으로 1번 구획의 목표들을 난다")
    ap.add_argument("--count", type=int, default=20, help="--fly에서 날 목표 수")
    ap.add_argument("--map", help="복셀맵 폴더. 없으면 8개 구획이 모두 있는 가장 최근 것")
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    NETS.mkdir(parents=True, exist_ok=True)
    save, memo = NETS / f"{a.name}.pt", OUT / f"{a.name}.json"
    me, log = grow(a.start, a.follow), dict(start=a.start, follow=a.follow, seed=a.seed, episodes=[], tests=[])
    memory, count = {k: torch.zeros((MEMORY, n) if n else MEMORY) for k, n in SHAPES.items()}, 0
    if save.exists():
        s = torch.load(save, weights_only=True)
        for k in ("actor", "actor_old", "critics", "critics_old", "opt_a", "opt_c"):
            getattr(me, k).load_state_dict(s[k])
        me.count, count, log = s["updates"], s["count"], json.loads(memo.read_text(encoding="utf-8"))
        for k in memory:
            memory[k][:min(count, MEMORY)] = s["memory"][k]
        print(f"이어서 합니다: 비행 {len(log['episodes'])}번, 경험 {count}개", flush=True)

    def keep():
        n = min(count, MEMORY)
        parts = {k: getattr(me, k).state_dict() for k in ("actor", "actor_old", "critics", "critics_old", "opt_a", "opt_c")}
        fresh = save.with_suffix(".new")
        torch.save(dict(parts, updates=me.count, count=count, memory={k: v[:n].clone() for k, v in memory.items()}), fresh)
        fresh.replace(save)                      # 저장하다 멈춰도 앞의 파일이 남는다
        memo.write_text(json.dumps(log, indent=1), encoding="utf-8")

    path = Path(a.map or log.get("map") or covering_map(range(1, 9)).parent)
    log["map"] = str(path)
    surface = VoxelSurface(path / "tsdf_map.npz")
    places = Places(surface, [1] if a.test or a.fly else range(2, 9), a.seed + 10 + len(log["episodes"]))
    print(f"복셀맵 {path.name}: 표면에서 1 m인 자리 {sum(map(len, places.spots.values()))}곳", flush=True)
    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    check_map(c)
    c.enableApiControl(True, NAME)
    c.armDisarm(True, NAME)
    if c.getMultirotorState(NAME).landed_state == airsim.LandedState.Landed:
        c.takeoffAsync(vehicle_name=NAME).join()
    drone, rng = Pilot(c), np.random.default_rng(a.seed + len(log["episodes"]))
    stay_awake()
    if a.fly:
        drone.reference = a.fly
        r = test(drone, lambda o, best: best, surface, a.count, draw=OUT / f"reference_{a.fly}.png")
        (OUT / f"reference_{a.fly}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
        c.hoverAsync(vehicle_name=NAME)
        for k, f in enumerate(r["flights"]):
            print(f"{k + 1:2d}. {f['end']}  {f['time']:4.1f}초  가장 가까웠던 거리 {f['nearest']:.2f} m  목표 {f['goal']}  끝난 곳 {f['last']}")
        return print(f"a* {a.fly}: 도착 {r['arrive']}/{r['goals']}  충돌 {r['crash']}  시간 초과 {r['late']}  최소 거리 {r['nearest']:.2f} m")

    def check(draw=None):
        r = test(drone, lambda o, best: me.act(o), surface, draw=draw)
        r["episode"] = len(log["episodes"])
        print(f"채점 (비행 {r['episode']}번 뒤, 1번 구획): 도착 {r['arrive']}/{r['goals']}  충돌 {r['crash']}  시간 초과 {r['late']}  최소 거리 {r['nearest']:.2f} m", flush=True)
        return r
    if a.test:
        return check(OUT / f"{a.name}.png")

    def update(times, actor):
        for _ in range(times if count >= 2 * BATCH else 0):
            i = torch.from_numpy(rng.integers(min(count, MEMORY), size=BATCH))
            batch = [memory[k][i] for k in SHAPES]
            if actor:
                me.learn(*batch)
            else:                                # 준비 단계: critic은 배우고, actor는 상하 행동만 a*를 보고 배운다
                o, best = batch[0], batch[5]
                with torch.no_grad():
                    goal = torch.cat([first(o)[:, :2], best[:, 2:]], 1)
                loss = ((me.actor(o) - goal) ** 2).mean()
                me.opt_a.zero_grad(); loss.backward(); me.opt_a.step()
                critic_only(me, batch)

    first = grow(a.start).actor                  # 2D 정책 그대로
    drone.ready = False
    comp, goal = 2, None
    while len(log["episodes"]) < a.episodes:
        n = len(log["episodes"])
        warm = n < WARMUP
        if n % MOVE == 0 or not drone.ready:
            comp = int(rng.integers(2, 9)) if n % MOVE == 0 else comp
            drone.start(places, comp)
            drone.ready, goal = True, None
        goal = places.pick(comp, drone.p)
        before, score = None, []

        def act(o, best):
            base = np.r_[me.act(o)[:2], best[2]] if warm else me.act(o)
            return base + rng.normal(0, NOISE, ACTIONS)

        def each(o, act_, best, end, tick):
            nonlocal before, count
            if before is not None:
                o1, a1, best1 = before
                r = float(np.clip(1 - ((a1 - best1) ** 2).sum(), -1.5, 1))
                r = -2.0 if end == "충돌" else 2.0 if end == "도착" else r
                score.append(r)
                if end == "도착":                # 끝난 것으로 치면 남은 보상을 잃어 도착을 피한다. 새 목표로 이어진 것으로 본다
                    o = drone.observe(places.pick(comp, drone.p))
                k = count % MEMORY
                for key, x in dict(o=o1, a=a1, r=r, o2=o, done=float(end == "충돌"), advice=best1).items():
                    memory[key][k] = torch.as_tensor(np.asarray(x, np.float32))
                count += 1
            before = None if end else (o, act_, best)

        end, took, nearest, _ = trip(drone, goal, act, each)
        drone.ready = end != "충돌"
        c.hoverAsync(vehicle_name=NAME)          # 비행 중에 배우면 명령이 늦어지므로, 한 번 날고 멈춰 서서 배운다
        update(UPDATES * len(score), not warm)
        log["episodes"].append(dict(comp=comp, end=end, time=round(took, 1), nearest=round(nearest, 2), reward=round(float(np.mean(score)) if score else 0, 3)))
        n += 1
        if n % 10 == 0:
            e = log["episodes"][-50:]
            print(f"{time.strftime('%H:%M')} 비행 {n:4d}  최근 {len(e)}번: 도착 {sum(x['end'] == '도착' for x in e)}  충돌 {sum(x['end'] == '충돌' for x in e)}  "
                  f"보상 {np.mean([x['reward'] for x in e]):.2f}   경험 {count}  갱신 {me.count}", flush=True)
        if n % a.check == 0 or n == a.episodes:
            c.hoverAsync(vehicle_name=NAME)
            keep()
            log["tests"].append(check(OUT / f"{a.name}.png"))
            rank = lambda t: (t["arrive"] - t["crash"], t["nearest"])
            if rank(log["tests"][-1]) >= max(map(rank, log["tests"])):
                torch.save(me.actor.state_dict(), NETS / f"{a.name}_best.pt")
            drone.ready = False
            keep()
        elif n % 50 == 0:
            c.hoverAsync(vehicle_name=NAME)
            keep()
    c.hoverAsync(vehicle_name=NAME).join()
    print("모두 끝났습니다.")


def critic_only(me, batch):
    """critic만 한 번 갱신한다. 준비 단계의 actor를 건드리지 않는다."""
    me.count += 1
    o, a, r, o2, done, _ = batch
    with torch.no_grad():
        a2 = me.actor_old(o2)
        q2 = torch.cat([c(torch.cat([o2, a2], 1)) for c in me.critics_old], 1).min(1).values
        target = r + 0.98 * (1 - done) * q2
    x = torch.cat([o, a], 1)
    loss = sum(((c(x)[:, 0] - target) ** 2).mean() for c in me.critics)
    me.opt_c.zero_grad(); loss.backward(); me.opt_c.step()
    with torch.no_grad():
        for new, old in ((me.actor, me.actor_old), (me.critics, me.critics_old)):
            for p, t in zip(new.parameters(), old.parameters()):
                t.lerp_(p, 0.005)


if __name__ == "__main__":
    main()
