"""위에서 본 탱크 한 구획의 2D 비행 환경. 여러 개를 한꺼번에 돌린다. 언리얼은 필요 없다.

  python -m src.learning.tank_env      학습 없이 참조 행동 두 가지만으로 날려 비교

드론은 배관과 기둥을 피해 목표점까지 간다. 목표의 절반은 벽 1.0~1.3 m 앞(점검 위치)이다.
움직임은 AirSim 드론에 맞췄다: 속도 명령을 0.75초 늦게 따라간다 (1 m/s에서 멈출 때 약 0.7 m 더 감).
"""
from pathlib import Path
import numpy as np
from src.control.reference_action import REFERENCES

ROOT = Path(__file__).resolve().parents[2]
HALF = np.array([5.0, 4.1])              # 구획 크기의 절반 (m). y는 보강재 앞면까지
BODY = 0.5                               # 중심에서 이보다 가까우면 충돌 (m)
LAG, TURN_LAG, TURN_MAX = 0.75, 0.2, 1.5         # 속도 지연 (s), 회전 지연 (s), 최대 회전 속도 (rad/s)
DT, LIMIT = 0.1, 400                     # 한 걸음 (s), 한 번에 최대 걸음 수
REACH, RAYS, SIGHT, POLES = 0.3, 36, 5.0, 4       # 도착 거리, 광선 수, 보는 거리 (m), 기둥 최대 수
OBS, ACT = RAYS + 9, 2
GUIDE, TIME_COST, ARRIVE, CRASH = 0.3, 0.2, 10, -20        # 전진 보상을 쓸 때: a* 비중, 시간 벌점, 도착, 충돌
ANGLES = np.arange(RAYS) * 2 * np.pi / RAYS - np.pi


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class TankEnv:
    def __init__(self, count, reference="velocity", seed=0, top=None, progress=False, slow=False):
        self.n, self.rng, self.fixed_top = count, np.random.default_rng(seed), top
        self.slow = slow                         # 모든 a*에 똑같이 목표 근처 감속을 넣는다
        self.progress, self.guide = progress, 0.0 if reference == "none" else GUIDE
        self.reference = REFERENCES["velocity" if reference == "none" else reference]
        self.p, self.v, self.goal, self.last = (np.zeros((count, 2)) for _ in range(4))
        self.yaw, self.spin, self.top = (np.zeros(count) for _ in range(3))
        self.pole, self.radius = np.zeros((count, POLES, 2)), np.zeros((count, POLES))
        self.steps = np.zeros(count, int)
        self.reset(np.ones(count, bool))

    def clear(self, p, i, room):
        """p가 i번 환경의 기둥에서 room보다 멀리 있는지."""
        return (np.linalg.norm(self.pole[i] - p[:, None], axis=2) - self.radius[i] > room).all(1)

    def place(self, i, room, wall):
        """기둥과 겹치지 않는 무작위 위치."""
        p, left = np.zeros((len(i), 2)), np.arange(len(i))
        while len(left):
            p[left] = self.rng.uniform(-1, 1, (len(left), 2)) * (HALF - wall)
            left = left[~self.clear(p[left], i[left], room)]
        return p

    def new_goal(self, i):
        g = self.place(i, 1.3, 1.3)
        inspect = np.flatnonzero(self.rng.random(len(i)) < 0.5)          # 벽 앞 점검 위치
        axis, sign = self.rng.integers(2, size=len(inspect)), self.rng.choice([-1, 1], len(inspect))
        at = g[inspect]
        at[np.arange(len(inspect)), axis] = sign * (HALF[axis] - self.rng.uniform(1.0, 1.3, len(inspect)))
        ok = self.clear(at, i[inspect], 1.3)
        g[inspect[ok]] = at[ok]
        self.goal[i] = g

    def reset(self, who):
        i = np.flatnonzero(who)
        if not len(i):
            return
        self.pole[i] = self.rng.uniform(-1, 1, (len(i), POLES, 2)) * (HALF - 0.8)
        self.radius[i] = self.rng.uniform(0.12, 0.35, (len(i), POLES))
        hide = np.arange(POLES) >= self.rng.integers(1, POLES + 1, len(i))[:, None]
        self.pole[i] = np.where(hide[..., None], 100.0, self.pole[i])    # 기둥은 1~4개
        self.p[i], self.v[i], self.last[i] = self.place(i, 1.1, 1.1), 0, 0
        self.yaw[i], self.spin[i], self.steps[i] = self.rng.uniform(-np.pi, np.pi, len(i)), 0, 0
        self.top[i] = self.fixed_top or self.rng.uniform(0.5, 2.0, len(i))
        self.new_goal(i)

    def obstacles(self):
        """모든 기둥과 벽 4면까지의 거리와 방향 (참조 행동과 채점용)."""
        to = self.pole - self.p[:, None]
        r = np.linalg.norm(to, axis=2)
        d = np.c_[r - self.radius, HALF - self.p, HALF + self.p]
        way = np.c_[np.arctan2(to[..., 1], to[..., 0]), np.tile([0, np.pi / 2, np.pi, -np.pi / 2], (self.n, 1))]
        return d, wrap(way - self.yaw[:, None])

    def body_speed(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.stack([c * self.v[:, 0] + s * self.v[:, 1], -s * self.v[:, 0] + c * self.v[:, 1]], 1)

    def goal_angle(self):
        to = self.goal - self.p
        return wrap(np.arctan2(to[:, 1], to[:, 0]) - self.yaw), np.linalg.norm(to, axis=1)

    def observe(self):
        """라이다 거리 36개, 목표 방향과 거리, 드론 속도, 최고 속도, 직전 행동."""
        a = self.yaw[:, None] + ANGLES
        ray = np.stack([np.cos(a), np.sin(a)], 2)
        with np.errstate(divide="ignore"):
            wall = ((np.sign(ray) * HALF - self.p[:, None]) / np.where(ray == 0, 1e-9, ray)).min(2)
        to = self.pole - self.p[:, None]
        along = np.einsum("nrk,npk->nrp", ray, to)
        miss = (to ** 2).sum(2)[:, None] - along ** 2
        depth = self.radius[:, None] ** 2 - miss
        hit = np.where((depth > 0) & (along > 0), along - np.sqrt(np.maximum(depth, 0)), np.inf).min(2)
        angle, dist = self.goal_angle()
        return np.c_[np.clip(np.minimum(wall, hit), 0, SIGHT) / SIGHT, np.sin(angle), np.cos(angle), np.minimum(dist, 5) / 5,
                     self.body_speed() / 2, self.spin / TURN_MAX, self.top / 2, self.last].astype(np.float32)

    def advice(self):
        """지금 상태의 참조 행동 a*"""
        d, side = self.obstacles()
        angle, dist = self.goal_angle()
        a = self.reference(angle, d, side, self.body_speed(), self.top)
        if self.slow:
            a[:, 0] = np.minimum(a[:, 0], np.minimum(1, np.maximum(0.25, 0.9 * dist) / self.top))
        return a

    def step(self, action, renew=True):
        """반환: 보상, 충돌, 시간 초과, 도착. renew면 도착한 드론에 새 목표를 준다 (끝내면 남은 보상을 잃어 도착을 피하게 된다)"""
        action = np.clip(action, -1, 1)
        reward = np.clip(1 - ((action - self.advice()) ** 2).sum(1), -1.5, 1)
        before = self.goal_angle()[1]
        heading = np.stack([np.cos(self.yaw), np.sin(self.yaw)], 1)
        self.v += (action[:, :1] * self.top[:, None] * heading - self.v) * (1 - np.exp(-DT / LAG))
        self.spin += (action[:, 1] * TURN_MAX - self.spin) * (1 - np.exp(-DT / TURN_LAG))
        self.p, self.yaw = self.p + self.v * DT, wrap(self.yaw + self.spin * DT)
        self.last, self.steps = action.astype(float), self.steps + 1
        self.gap = self.obstacles()[0].min(1)
        dist = self.goal_angle()[1]
        crash, there = self.gap < BODY, dist < REACH
        there &= ~crash
        if self.progress:                        # 목표에 가까워진 만큼 점수. 가만히 있으면 손해다
            reward = self.guide * (reward - 1) + (before - dist) / (self.top * DT) - TIME_COST
            reward = np.where(crash, CRASH, np.where(there, ARRIVE, reward))
        else:                                    # 기준 논문의 보상
            reward = np.where(crash, -2, np.where(there, 2, reward))
        if renew and there.any():
            self.new_goal(np.flatnonzero(there))
        return reward, crash, (self.steps >= LIMIT) & ~crash, there


def evaluate(act, top, trips=500, seed=12345, slow=False):
    """같은 500개 문제를 한 번씩 난다. act(env, obs) -> 행동"""
    env = TankEnv(trips, seed=seed, top=top, slow=slow)
    state, near, time, turns = np.zeros(trips, int), np.full(trips, np.inf), np.zeros(trips), np.zeros(trips)
    for _ in range(LIMIT):
        before = env.last[:, 0].copy()
        a = act(env, env.observe())
        _, crash, _, there = env.step(a, renew=False)
        fly = state == 0
        near[fly], time[fly] = np.minimum(near, env.gap)[fly], env.steps[fly] * DT
        turns[fly] += (np.sign(before) * np.sign(env.last[:, 0]) < 0)[fly]       # 앞뒤로 흔들린 횟수
        state[fly & crash], state[fly & there] = 1, 2
        if (state > 0).all():
            break
    ok = state == 2
    return dict(arrive=ok.mean() * 100, crash=(state == 1).mean() * 100, stuck=(state == 0).mean() * 100,
                time=time[ok].mean() if ok.any() else np.nan, nearest=np.percentile(near, 5), shakes=turns.mean())


def table(name, top, r):
    return (f"{name:20s} {top:3.1f} m/s   도착 {r['arrive']:5.1f}%   충돌 {r['crash']:5.1f}%   못 감 {r['stuck']:5.1f}%   "
            f"도착 시간 {r['time']:5.1f}초   최소 거리(하위 5%) {r['nearest']:4.2f} m   흔들림 {r['shakes']:4.1f}회")


if __name__ == "__main__":
    for name in REFERENCES:
        def act(env, obs):
            env.reference = REFERENCES[name]
            return env.advice()
        for top in (0.5, 1.0, 2.0):
            print(table(name, top, evaluate(act, top)))
