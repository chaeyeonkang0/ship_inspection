"""CAD로 점검할 곳을 정하고, 가까운 곳끼리 묶어 영역으로 만든다. 언리얼과 복셀맵은 필요 없다.

  python -m src.planning.spots              8개 구획 전체
  python -m src.planning.spots 1 2          1번과 2번 구획만

1. 후보: 벽마다 가장 튀어나온 구조물에서 1 m 떨어진 자리를 0.3 m 간격으로 놓는다. 다른 벽과도 1 m를 지킨다.
2. 고르기: 앞 카메라(D455)에 새로 보이는 면이 가장 많은 자리부터, 볼 수 있는 면의 98%를 덮을 때까지 고른다.
3. 묶기: 한 벽의 자리들을 이동 시간이 긴 쪽으로 반씩 나누어 한 영역을 MOST곳 이하로 만들고, 영역 안의 순서를 정한다.
결과: results/spots/<구획>.csv (name,x,y,z,wx,wy,region. wx, wy는 벽을 보는 방향), .md
"""
import argparse
import time
from pathlib import Path
import numpy as np
from src.allocation.visits import CLIMB, FLAT, greedy_order, segment
from src.planning import sweep
from src.planning.cad import FIRST, PITCH, CadMap

ROOT = Path(__file__).resolve().parents[2]
STOP, STEP, ENOUGH, MOST = 1.0, 0.3, 0.98, 10
VIEW = 87.0, float(np.degrees(2 * np.arctan(np.tan(np.radians(43.5)) * 480 / 848)))     # 앞 카메라의 가로, 세로 시야각


def keep_out(cad):
    """설 수 없는 칸: 벽과 보강재에서 1 m 안 (칸 중심으로 재므로 0.95), 바닥과 천장에서 0.6 m 안"""
    whole, low, high = cad.occupied, cad.index([0, 0, 0.15])[2], cad.index([0, 0, 9.8])[2]
    blocked = cad.near(0.6)
    cad.occupied = whole.copy()
    cad.occupied[:, :, :low] = cad.occupied[:, :, high:] = False
    blocked |= cad.near(STOP - 0.05)
    cad.occupied = whole
    return blocked


def wall_spots(cad, blocked, comp, wall, count=1500):
    """반환: 고른 자리 (n, 3), 벽 방향, 볼 수 있는 면의 비율, 고른 자리에서 보이는 비율"""
    axis, sign = sweep.WALLS[wall]
    target, normal = sweep.wall_target(cad, comp, wall, count)
    face, p = np.zeros(2), np.zeros(3)
    face[axis], p[axis] = sign, cad.standoff_plane(comp, axis, sign) - sign * STOP
    middle, spots = (FIRST + PITCH * (comp - 1), 0.0)[1 - axis], []
    for o in np.arange(-4.2, 4.21, STEP):
        for z in np.arange(0.7, 9.31, STEP):
            p[1 - axis], p[2] = middle + o, z
            if not blocked[tuple(cad.index(p))]:
                spots.append(p.copy())
    edge = np.array(cad.shape) - 1
    solid = lambda q: cad.occupied[tuple(np.moveaxis(np.clip(cad.index(q), 0, edge), -1, 0))]
    see = np.array([sweep.seen(solid, target, normal, [(q, face)]) for q in spots])
    can = see.any(0)
    left, pick = can.copy(), []
    while left.sum() > (1 - ENOUGH) * can.sum():
        pick.append(int((see & left).sum(1).argmax()))
        left &= ~see[pick[-1]]
    return np.array(spots)[pick], face, can.mean(), see[pick].any(0).mean()


def bundle(p):
    """가까운 자리끼리 묶은 번호들. 상하는 느리므로 시간으로 바꿔 긴 쪽을 자른다."""
    if len(p) <= MOST:
        return [np.arange(len(p))]
    t = p / (FLAT, FLAT, CLIMB)
    order = np.argsort(t[:, np.ptp(t, axis=0).argmax()], kind="stable")
    return [half[i] for half in np.array_split(order, 2) for i in bundle(p[half])]


def order_of(p):
    """영역 안에서 도는 순서: 어디서 시작하든 가장 가까운 곳부터 가 보고, 가장 빠른 것"""
    cost = segment(p[None] - p[:, None])
    ways = [[s] + greedy_order(cost, s, [i for i in range(len(p)) if i != s]) for s in range(len(p))]
    return min(ways, key=lambda w: sum(cost[a, b] for a, b in zip(w, w[1:])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("comps", nargs="*", type=int, default=[])
    comps = ap.parse_args().comps or list(range(1, 9))
    sweep.FOV_H, sweep.FOV_V = VIEW
    began, cad = time.time(), CadMap()
    blocked = keep_out(cad)
    out = ROOT / "results" / "spots"
    out.mkdir(parents=True, exist_ok=True)
    rows = ["| 구획 | 벽 | 볼 수 있는 면 | 고른 자리에서 보이는 면 | 자리 | 영역 |", "|---|---|---|---|---|---|"]
    lines, regions = ["name,x,y,z,wx,wy,region"], 0
    for comp in comps:
        for wall in sweep.WALLS:
            p, face, can, got = wall_spots(cad, blocked, comp, wall)
            groups = bundle(p)
            for g in groups:
                regions += 1
                for k in order_of(p[g]):
                    q = p[g][k]
                    lines.append(f"{comp}-{wall}-{len(lines)},{q[0]:.2f},{q[1]:.2f},{q[2]:.2f},{face[0]:.0f},{face[1]:.0f},{regions}")
            rows.append(f"| {comp} | {wall} | {can:.1%} | {got:.1%} | {len(p)} | {len(groups)} |")
            print(rows[-1], f"{time.time() - began:.0f}초", flush=True)
    name = "all" if len(comps) == 8 else "comp" + "_".join(map(str, comps))
    (out / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    text = f"CAD로 정한 점검할 곳 **{len(lines) - 1}곳**, 영역 **{regions}개**. 보이는 면은 계산한 값이고 촬영한 것이 아니다.\n\n"
    (out / f"{name}.md").write_text(text + "\n".join(rows) + "\n", encoding="utf-8")
    print(text, "결과:", out / f"{name}.csv")


if __name__ == "__main__":
    main()
