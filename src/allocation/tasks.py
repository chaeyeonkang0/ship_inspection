"""드론 여러 대에 벽 점검을 나누는 문제와 단순한 방법들. GAT가 이 방법들보다 나은지 비교할 기준이다. 언리얼은 필요 없다.

  python -m src.allocation.tasks          드론 1, 2, 3대의 임무 시간

작업은 8개 구획 x 4면 = 32개. 점검 시간은 sweep.py의 경로 길이로, 이동 거리는 통로 한가운데를 지나는 길로 계산한다.
가정: 배관 때문에 돌아가는 시간, 통로에서 서로 기다리는 시간, 가속과 감속은 넣지 않았다. 실제 비행은 이보다 길다.
"""
from pathlib import Path
import numpy as np
from src.planning.cad import FIRST, PITCH, CadMap
from src.planning.sweep import WALLS, wall_sweeps

ROOT = Path(__file__).resolve().parents[2]
SWEEP, TRAVEL = 1.0, 1.5                 # 점검 / 이동 속도 (m/s), auto_inspect와 같다
GATE_Z, GATE_SIDE = 5.0, 1.15
START = np.array([0.1, 0.0, 1.5])        # 모든 드론이 1번 구획에서 출발


def distance(a, b):
    """a에서 b까지 날아가는 거리. 다른 구획이면 사이의 통로를 모두 지난다."""
    here, there = (int(round((p[0] - FIRST) / PITCH)) for p in (a, b))
    way, points = (1 if there > here else -1), [a]
    for k in range(here, there, way):
        wall = FIRST + PITCH * (k + way / 2)
        points += [np.array([wall + s * way * GATE_SIDE, 0.0, GATE_Z]) for s in (-1, 1)]
    return np.linalg.norm(np.diff(np.array(points + [b]), axis=0), axis=1).sum()


class Problem:
    """작업 i: 이름, 시작점, 끝점, 점검 시간. travel[i, j]: i를 끝내고 j를 시작할 때까지 걸리는 시간 (i = 32는 출발점)"""

    def __init__(self):
        cad = CadMap()
        self.names, self.start, self.end, self.work = [], [], [], []
        for comp in range(1, 9):
            for wall in WALLS:
                line = np.array([p for row in wall_sweeps(cad, comp, wall) for p in row[:2]])
                self.names.append((comp, wall))
                self.start.append(line[0])
                self.end.append(line[-1])
                self.work.append(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() / SWEEP)
        self.work = np.array(self.work)
        self.travel = np.array([[distance(a, b) / TRAVEL for b in self.start] for a in self.end + [START]])

    def times(self, routes):
        """드론마다 자기 순서대로 점검하는 데 걸리는 시간 (초)."""
        out = []
        for route in routes:
            here, t = len(self.names), 0.0
            for i in route:
                t, here = t + self.travel[here, i] + self.work[i], i
            out.append(t)
        return np.array(out)


def nearest(p, drones):
    """먼저 끝난 드론이 가장 가까운 벽을 맡는다."""
    left, routes, free = set(range(len(p.names))), [[] for _ in range(drones)], np.zeros(drones)
    here = [len(p.names)] * drones
    while left:
        k = int(free.argmin())
        i = min(left, key=lambda j: p.travel[here[k], j])
        free[k] += p.travel[here[k], i] + p.work[i]
        here[k] = i
        routes[k].append(i)
        left.remove(i)
    return routes


def split(p, drones):
    """구획을 앞에서부터 이어진 묶음으로 나누고, 묶음 안에서는 가까운 벽부터 간다."""
    routes = []
    for part in np.array_split(np.arange(1, 9), drones):
        here, route = len(p.names), []
        for comp in part:
            left = {i for i, (c, _) in enumerate(p.names) if c == comp}
            while left:
                here = min(left, key=lambda j: p.travel[here, j])
                route.append(here)
                left.remove(here)
        routes.append(route)
    return routes


def improve(p, routes, tries=20000, seed=0):
    """작업을 무작위로 옮기거나 바꿔 보고 좋아지면 받아들인다. 정답에 가까운 값을 어림하는 용도."""
    rng, best = np.random.default_rng(seed), [list(r) for r in routes]
    score = lambda t: t.max() + 0.01 * t.sum()
    now = p.times(best)
    for _ in range(tries):
        new = [list(r) for r in best]
        a, b = rng.integers(len(new), size=2)
        if not new[a]:
            continue
        i = new[a].pop(rng.integers(len(new[a])))
        if rng.random() < 0.5 and new[b]:
            j = rng.integers(len(new[b]))
            i, new[b][j] = new[b][j], i
            new[a].insert(rng.integers(len(new[a]) + 1), i)
        else:
            new[b].insert(rng.integers(len(new[b]) + 1), i)
        t = p.times(new)
        if score(t) < score(now):
            best, now = new, t
    return best


def main():
    p = Problem()
    lines = [f"작업 {len(p.names)}개, 점검 시간만 더하면 {p.work.sum() / 60:.0f}분",
             "드론  방법      임무 시간   이동 시간 합   가장 바쁜/한가한 드론"]
    for drones in (1, 2, 3):
        options = {"nearest": nearest(p, drones), "split": split(p, drones)}
        options["search"] = min((improve(p, r) for r in options.values()), key=lambda r: p.times(r).max())
        for name, routes in options.items():
            assert sorted(i for r in routes for i in r) == list(range(len(p.names)))      # 빠짐과 중복이 없는지
            t = p.times(routes)
            lines.append(f"{drones}대   {name:8s} {t.max() / 60:6.1f}분   {(t.sum() - p.work.sum()) / 60:6.1f}분"
                         f"        {t.max() / 60:.1f} / {t.min() / 60:.1f}분")
    print("\n".join(lines))
    out = ROOT / "results" / "allocation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
