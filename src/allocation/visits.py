"""드론 2대가 지점들을 나누어 들르는 문제. 이동 시간, 통로 순서, 비교할 단순한 방법들. 언리얼은 필요 없다.

이동 시간: 구획 안은 곧게, 다른 구획으로는 통로 가운데를 지난다. 1대로 10곳을 난 기록(results/visit_points/20261230_122625)에
  맞춘 식이고, 그 기록과는 지점마다 평균 1.2초 차이 난다.
통로: 한 번에 한 대만 지난다. 다른 드론이 먼저 잡은 시간이면 앞에서 기다린다.
빠진 것: 같은 구획 안에서 서로 비켜 가는 시간, 새 물체를 돌아가는 시간, 출발점으로 돌아오는 시간.
"""
import csv
from pathlib import Path
import numpy as np
from src.planning.cad import FIRST, LOW, PITCH, VOXEL, CadMap

ROOT = Path(__file__).resolve().parents[2]
SPOTS = ROOT / "data" / "allocation" / "spots.npy"
FLAT, CLIMB, SETTLE, HOLD = 0.65, 0.3, 1.25, 2.0     # 수평, 상하 속도 (m/s), 구간마다 멈추는 시간 (s), 지점에 머무는 시간 (s)
GATE, SIDE = np.array([0.0, 5.0]), 1.15              # 통로 가운데의 y, z, 통로 앞뒤에서 줄을 맞추는 거리 (m)
CROSS, NEXT = 2 * SIDE / 0.5 + SETTLE, (PITCH - 2 * SIDE) / FLAT + SETTLE    # 통로를 건너는 시간, 다음 통로까지 가는 시간
STARTS = np.array([[FIRST, 0.0, 3.0], [FIRST, -2.0, 3.0]])                  # Drone1, Drone2의 출발 위치


def read_points(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(line for line in f if line.strip() and not line.startswith("#")))
    return [(r["name"], np.array([float(r[k]) for k in "xyz"])) for r in rows]


def spots():
    """설계도 표면에서 1.0~1.4 m 떨어진 자리들 (3번 구획 기준, x는 구획 가운데에서). 학습과 시험 문제를 여기서 뽑는다."""
    if not SPOTS.exists():
        cad = CadMap()
        cells = LOW + (np.argwhere(cad.near(1.4) & ~cad.near(1.0)) + 0.5) * VOXEL
        cells[:, 0] -= FIRST + 2 * PITCH
        inside = (np.abs(cells[:, 0]) < 4) & (np.abs(cells[:, 1]) < 4) & (cells[:, 2] > 1.5) & (cells[:, 2] < 8.6)
        SPOTS.parent.mkdir(parents=True, exist_ok=True)
        np.save(SPOTS, np.random.default_rng(0).permutation(cells[inside]).astype(np.float32))
    return np.load(SPOTS)


def make(rng, count, most, least=4, test=False, size=None):
    """무작위 문제 count개. 반환: 위치 (count, 2 + most, 3), 있는 지점 (count, 2 + most). 앞의 두 줄은 드론의 출발 위치다."""
    pool = spots()
    cut = int(len(pool) * 0.8)                       # 시험에 쓰는 자리는 학습에 쓰지 않는다
    pool = pool[cut:] if test else pool[:cut]
    p = pool[rng.integers(len(pool), size=(count, 2 + most))].astype(float)
    wide = rng.integers(1, 9, count)                 # 지점이 퍼져 있는 구획 수
    first = rng.integers(0, 9 - wide)
    comp = first[:, None] + (rng.random((count, 2 + most)) * wide[:, None]).astype(int)
    p[..., 0] += FIRST + PITCH * comp
    together = rng.random(count) < 0.5               # 절반은 두 대가 1번 구획에서 나란히 출발한다
    p[together, :2] = STARTS
    here = np.arange(most) < (np.full(count, size) if size else rng.integers(least, most + 1, count))[:, None]
    return p, np.c_[np.zeros((count, 2), bool), here]


def segment(d):
    return np.maximum(np.linalg.norm(d[..., :2], axis=-1) / FLAT, np.abs(d[..., 2]) / CLIMB) + SETTLE


def comp_of(p):
    return np.round((p[..., 0] - FIRST) / PITCH).astype(int)


def gate_side(comp, way):
    """구획 comp에서 way(±1) 쪽 통로 앞의 점"""
    x = FIRST + PITCH * (comp + way / 2) - way * SIDE
    return np.stack([x, np.full_like(x, GATE[0]), np.full_like(x, GATE[1])], -1)


def split_trip(a, b):
    """a -> b를 나눈 것: 건너는 통로 수, 방향, 첫 구간(통로 앞까지)과 마지막 구간의 벡터"""
    ca, cb = np.broadcast_arrays(comp_of(a), comp_of(b))
    n, way = np.abs(cb - ca), np.where(cb >= ca, 1, -1)
    return n, way, gate_side(ca, way) - a, b - gate_side(cb, -way)


def travel(a, b):
    """기다림이 없을 때 a에서 b까지 (시간 s, 거리 m). 모양이 맞으면 한꺼번에 계산한다."""
    n, _, out, last = split_trip(a, b)
    far = n > 0
    t = np.where(far, segment(out) + segment(last) + n * CROSS + (n - 1) * NEXT, segment(b - a))
    d = np.linalg.norm(b - a, axis=-1)
    d = np.where(far, np.linalg.norm(out, axis=-1) + np.linalg.norm(last, axis=-1) + n * 2 * SIDE + (n - 1) * (PITCH - 2 * SIDE), d)
    return t, d


class Fleet:
    """문제 B개를 한꺼번에 진행한다. 할 일이 먼저 끝난 드론이 다음 지점을 하나 고른다 (자기 자신을 고르면 그만 난다)."""

    def __init__(self, pos, here):
        self.pos, self.left = pos, here.copy()       # left: 아직 아무도 맡지 않은 지점
        self.b = np.arange(len(pos))
        self.at = np.tile([0, 1], (len(pos), 1))     # 드론이 있거나 가고 있는 자리
        self.free = np.zeros((len(pos), 2))          # 드론의 지금 할 일이 끝나는 시각
        self.off = np.zeros((len(pos), 2), bool)     # 그만 난 드론
        self.booked = np.full((len(pos), 2, 7, 2), -1.0)     # 드론이 통로를 잡아 둔 시간 (들어감, 나옴)
        self.flown, self.waited = np.zeros((len(pos), 2)), np.zeros((len(pos), 2))

    @property
    def done(self):
        return ~self.left.any(1) | self.off.all(1)

    @property
    def turn(self):
        """이번에 고를 드론"""
        return np.where(self.off, np.inf, self.free).argmin(1)

    @property
    def span(self):
        return self.free.max(1)

    def arrivals(self, k):
        """드론 k가 지금 할 일을 마치고 각 자리로 갈 때 도착하는 시각 (B, N)과 통로를 잡는 시간 (B, N, 7, 2)"""
        a, free, other = self.pos[self.b, self.at[self.b, k]], self.free[self.b, k], self.booked[self.b, 1 - k]
        n, way, out, last = split_trip(a[:, None], self.pos)
        here, t = comp_of(a)[:, None], free[:, None] + np.where(n > 0, segment(out), segment(self.pos - a[:, None]))
        book = np.full((*n.shape, 7, 2), -1.0)
        for g in range(int(n.max(initial=0))):
            go = n > g
            gate = np.where(go, here + np.where(way > 0, g, -1 - g), 0)
            i, j = other[self.b[:, None], gate, 0], other[self.b[:, None], gate, 1]
            enter = np.where((t < j) & (t + CROSS > i), j, t)        # 다른 드론이 쓰는 시간이면 나올 때까지 기다린다
            r, c = np.nonzero(go)
            book[r, c, gate[r, c]] = np.stack([enter, enter + CROSS], -1)[r, c]
            t = np.where(go, enter + CROSS + np.where(n > g + 1, NEXT, segment(last)), t)
        return t, book

    def step(self, pick, arrive=None):
        """turn인 드론이 자리 pick을 맡는다. 반환: 늘어난 전체 시간, 늘어난 거리 (끝난 문제는 0)"""
        k, live, before = self.turn, ~self.done, self.span
        t, book = arrive or self.arrivals(k)
        b = self.b
        stop = live & (pick == self.at[b, k])
        go = live & ~stop
        assert self.left[b, pick][go].all()
        plain, far = travel(self.pos[b, self.at[b, k]], self.pos[b, pick])
        self.waited[b, k] += np.where(go, t[b, pick] - self.free[b, k] - plain, 0)
        self.free[b, k] = np.where(go, t[b, pick] + HOLD, self.free[b, k])
        self.booked[b[go], k[go]] = book[b, pick][go]
        self.at[b, k] = np.where(go, pick, self.at[b, k])
        self.left[b[go], pick[go]] = False
        self.off[b, k] |= stop
        far = np.where(go, far, 0)
        self.flown[b, k] += far
        return self.span - before, far


def nearest(fleet):
    """먼저 끝난 드론이 가장 빨리 닿는 지점을 맡는다."""
    while not fleet.done.all():
        got = fleet.arrivals(fleet.turn)
        fleet.step(np.where(fleet.left, got[0], np.inf).argmin(1), got)
    return fleet


def follow(pos, here, routes):
    """정해 둔 순서대로 난다. routes (B, 2, M): 자리 번호, 남는 칸은 -1. 반환: 다 끝난 Fleet"""
    f, at = Fleet(pos, here), np.zeros((len(pos), 2), int)
    routes = np.concatenate([routes, np.full((*routes.shape[:2], 1), -1)], 2)
    while not f.done.all():
        k = f.turn
        want = routes[f.b, k, at[f.b, k]]
        f.step(np.where(want < 0, f.at[f.b, k], want))
        at[f.b, k] = np.minimum(at[f.b, k] + 1, routes.shape[2] - 1)
    return f


def pack(routes, size):
    return np.array([[r + [-1] * (size - len(r)) for r in pair] for pair in routes])


def greedy_order(cost, start, items):
    out, left, now = [], set(items), start
    while left:
        now = min(left, key=lambda j: cost[now, j])
        out.append(now)
        left.remove(now)
    return out


def split(pos, here):
    """지점을 앞뒤(x)로 반씩 나누고, 자기 몫에서는 가까운 지점부터 간다. 문제 하나."""
    ids = np.flatnonzero(here)
    ids = ids[np.lexsort((pos[ids, 1], comp_of(pos[ids])))]
    cost = travel(pos[:, None], pos[None])[0]
    half = np.array_split(ids, 2)
    size = len(ids)
    both = [[greedy_order(cost, 0, half[i]), greedy_order(cost, 1, half[1 - i])] for i in (0, 1)]
    f = follow(np.repeat(pos[None], 2, 0), np.repeat(here[None], 2, 0), pack(both, size))
    return both[int(f.span.argmin())]


def search(pos, here, routes, rounds=150, tries=64, seed=0):
    """작업을 무작위로 옮기거나 바꿔 보고 좋아지면 받아들인다 (rounds x tries번). 정답에 가까운 값을 어림하는 용도. 문제 하나."""
    rng, size = np.random.default_rng(seed), int(here.sum())
    many = np.repeat(pos[None], tries, 0), np.repeat(here[None], tries, 0)
    score = lambda f: f.span + 0.01 * f.flown.sum(1)
    best, now = routes, np.inf
    for _ in range(rounds):
        news = [best]
        while len(news) < tries:
            new = [list(r) for r in best]
            for _ in range(rng.integers(1, 4)):
                a, b = rng.integers(2, size=2)
                if not new[a]:
                    continue
                kind, i = rng.random(), rng.integers(len(new[a]))
                if kind < 0.25:                      # 한 구간을 거꾸로
                    j = rng.integers(len(new[a]))
                    i, j = min(i, j), max(i, j) + 1
                    new[a][i:j] = new[a][i:j][::-1]
                elif kind < 0.55 and new[b]:         # 맞바꾸기
                    j = rng.integers(len(new[b]))
                    new[a][i], new[b][j] = new[b][j], new[a][i]
                else:                                # 옮기기
                    x = new[a].pop(i)
                    new[b].insert(rng.integers(len(new[b]) + 1), x)
            news.append(new)
        s = score(follow(*many, pack(news, size)))
        if s.min() < now - 1e-9:
            best, now = news[int(s.argmin())], s.min()
    return best
