"""드론 2대가 나누어 받은 지점들을 함께 돈다. NTNU_BallastTank_Complex 맵에서 실행.

  python -m src.simulator.settings --drones 2      먼저 한 번: 드론 2대 설정을 쓰고 플레이를 다시 누른다
  python -m src.allocation.gat                     지점을 2대에 나눈다 -> results/allocation/points/drone1.csv, drone2.csv
  python -m src.inspection.two_drones              나눈 대로 난다
  python -m src.inspection.two_drones --drone1 파일.csv --drone2 파일.csv

드론마다 프로그램을 따로 띄워 visit_points.py의 방법으로 난다. 두 프로그램은 위치와 속도, 통로를 누가 쓰는지만 서로 알려 준다.
  통로: 한 대가 맡으면 다른 드론은 구획 옆쪽에서 기다린다.
  서로 피하기: 다른 드론도 장애물로 보고 벽과 같은 속도 포텐셜로 밀어낸다. 속도항에는 두 드론의 상대 속도를 넣는다.
    --peer static은 속도항을 뺀 것, --peer brake는 포텐셜 대신 멈출 수 있는 속도로 줄이는 것이다 (비교용).
위치와 속도는 시뮬레이터 참값이다. 결과: results/two_drones/<날짜_시각>/ report.md, path.png, track1.csv, track2.csv
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
from src.allocation.visits import HOLD, STARTS, read_points, travel
from src.planning.cad import FIRST, LOW, PITCH, VOXEL, CadMap

ROOT = Path(__file__).resolve().parents[2]
POINTS = ROOT / "results" / "allocation" / "points"
COLORS = ("#2a6fdb", "#e07b1a")


def fly(me, points, policy, spots, owner, ready, over, back):
    """드론 한 대. 프로그램을 따로 띄우므로, DRONE을 정한 다음에 비행 코드를 불러온다."""
    os.environ["DRONE"] = f"Drone{me + 1}"
    import airsim
    from src.inspection.visit_points import NAME, PORT, Marks, Team, Visitor, tour
    from src.learning.fly import load
    from src.sensors.scanner import check_map
    try:
        c = airsim.MultirotorClient(port=PORT, timeout_value=60)
        c.ping()
        check_map(c)
        c.enableApiControl(True, NAME)
        c.armDisarm(True, NAME)
        if c.getMultirotorState(NAME).landed_state == airsim.LandedState.Landed:
            c.takeoffAsync(vehicle_name=NAME).join()
        marks = Marks(c, [(p, np.array([0, 0, -0.3])) for _, p in points], fresh=False)
        marks.BLUE = [0.1, 0.4, 1.0, 1.0] if me == 0 else [1.0, 0.45, 0.05, 1.0]
        team = Team(me, spots, owner)
        cad = CadMap()
        cad.points = cad.normals = None                  # 큰 배열 (300 MB). 비행에는 쓰지 않는다
        drone = Visitor(c, cad, load(policy, "slow"), marks, team)
        team.tell(*drone.s.motion())
        ready.wait(120)                                  # 둘 다 준비되면 함께 출발한다
        began = time.time()
        rows, stopped = tour(drone, points)
        took = time.time() - began
        if not stopped:
            team.drop()
        over[me] = 1
        rest, end = drone.s.position(), time.time() + 600
        while not all(over) and time.time() < end:       # 먼저 끝난 드론은 제자리에 떠서 다른 드론을 피한다
            time.sleep(0.5) if stopped else drone.stay(rest, 0.5)
        if me == 1 and not stopped:                      # 다른 드론 위에 내려앉지 않게 옆으로 비킨 다음 착륙한다
            here, peer = drone.s.position(), team.peer()[0]
            if np.linalg.norm((here - peer)[:2]) < 2:
                middle = FIRST + PITCH * np.round((here[0] - FIRST) / PITCH)
                spots_ = [np.array([middle, y, here[2]]) for y in (-2.0, 0.0, 2.0)]
                drone.go(max(spots_, key=lambda q: np.linalg.norm((q - peer)[:2])), np.array([1.0, 0.0]), 1.0)
        over[me] = 2
        while min(over) < 2 and time.time() < end:       # 둘 다 자리를 잡은 다음 함께 착륙한다
            time.sleep(0.5) if stopped else drone.stay(drone.s.position(), 0.5)
        back.put((me, rows, stopped, took, drone.waited, drone.flown, np.array(drone.track).reshape(-1, 8), drone.new * VOXEL + LOW + VOXEL / 2))
        c.hoverAsync(vehicle_name=NAME)
        c.landAsync(timeout_sec=40, vehicle_name=NAME).join()
        c.armDisarm(False, NAME)
        c.enableApiControl(False, NAME)
    except BaseException as e:
        ready.abort()
        over[me] = 2
        back.put((me, [(n, "가지 못함", 0.0, None) for n, _ in points], f"{type(e).__name__}: {e}", 0.0, 0.0, {}, np.zeros((0, 8)), np.zeros((0, 3))))
        raise


def together(tracks):
    """같은 시각에 두 드론 중심 사이의 거리: (시각, 거리)"""
    a, b = tracks
    if min(len(a), len(b)) < 2:
        return np.zeros((0, 2))
    t = np.arange(max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0]), 0.1)
    p = [np.stack([np.interp(t, x[:, 0], x[:, k]) for k in (1, 2, 3)], 1) for x in (a, b)]
    return np.c_[t, np.linalg.norm(p[0] - p[1], axis=1)]


def draw(path, cad, points, results, gap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    every = np.array([p for part in points for _, p in part])
    x0, x1 = every[:, 0].min() - 5, every[:, 0].max() + 5
    fig, axes = plt.subplots(3, 1, figsize=(max(9, 4 + (x1 - x0) / 3), 14), gridspec_kw=dict(height_ratios=(5, 5, 2)))
    for ax, b, name, cut in ((axes[0], 1, "y (m)", 5.0), (axes[1], 2, "z (m)", 0.0)):
        flat = np.take(cad.occupied, cad.index([0, cut, cut])[3 - b], axis=3 - b)
        ax.imshow(flat.T, origin="lower", cmap="Greys", vmax=2, interpolation="nearest",
                  extent=(LOW[0], LOW[0] + flat.shape[0] * VOXEL, LOW[b], LOW[b] + flat.shape[1] * VOXEL))
        for r in results:
            ax.plot(r[7][:, 0], r[7][:, b], "s", color="#d8b4b0", ms=2, zorder=1)
        for k, (part, r) in enumerate(zip(points, results)):
            ax.plot(r[6][:, 1], r[6][:, 1 + b], color=COLORS[k], lw=1.6, label=f"Drone{k + 1}", zorder=3)
            for i, ((_, p), row) in enumerate(zip(part, r[1])):
                ax.plot(p[0], p[b], "o" if row[1] == "도착" else "X", color=COLORS[k] if row[1] == "도착" else "#d62728", ms=9, zorder=4)
                ax.annotate(str(i + 1), (p[0], p[b]), xytext=(7, 6), textcoords="offset points", fontsize=11, color=COLORS[k], weight="bold")
        ax.set(xlim=(x0, x1), xlabel="x (m)", ylabel=name, aspect="equal")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Top view (number: visiting order, X: not reached, pink: objects not in CAD)"), axes[1].set_title("Side view")
    axes[2].plot(gap[:, 0], gap[:, 1], color="#444")
    axes[2].axhline(1.0, color="#d62728", ls="--", lw=1)
    axes[2].set(xlabel="time (s)", ylabel="m", title="Distance between drone centers (red: bodies touch at 1.0 m)", ylim=(0, None))
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drone1", default=str(POINTS / "drone1.csv"))
    ap.add_argument("--drone2", default=str(POINTS / "drone2.csv"))
    ap.add_argument("--policy", default="td3_potential_1")
    ap.add_argument("--peer", choices=("potential", "static", "brake"), default="potential")
    a = ap.parse_args()
    os.environ["PEER_RULE"] = a.peer                     # 따로 띄우는 두 프로그램이 이어받는다
    points, cad = [read_points(f) for f in (a.drone1, a.drone2)], CadMap()
    blocked = cad.near(0.6)
    bad = [n for part in points for n, p in part if not cad.inside(cad.index(p)) or blocked[tuple(cad.index(p))]]
    if bad:
        sys.exit(f"설계도의 벽이나 보강재에서 0.6 m 안이거나 탱크 밖인 지점: {', '.join(bad)}")
    plan = [sum(travel(u, v)[0] + HOLD for u, v in zip([s] + [p for _, p in part], [p for _, p in part])) for s, part in zip(STARTS, points)]
    spots, owner, ready, over, back = mp.Array("d", 14), mp.Array("i", [-1] * 7), mp.Barrier(2), mp.Array("i", [0, 0]), mp.Queue()
    jobs = [mp.Process(target=fly, args=(k, points[k], a.policy, spots, owner, ready, over, back)) for k in (0, 1)]
    for j in jobs:
        j.start()
    results = sorted((back.get(timeout=1200) for _ in jobs), key=lambda r: r[0])
    began = min((r[6][0, 0] for r in results if len(r[6])), default=0.0)
    for r in results:
        r[6][:, 0] -= began
    gap = together([r[6] for r in results])
    out = ROOT / "results" / "two_drones" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    count, ok = sum(map(len, points)), sum(row[1] == "도착" for r in results for row in r[1])
    text = [f"드론 2대로 지점 {count}개 중 **{ok}개 도착**, 전체 {max(r[3] for r in results):.0f}초 (계산한 예상 {max(plan):.0f}초)", "",
            f"- 두 드론 중심 사이가 가장 가까웠던 거리: {gap[:, 1].min():.2f} m (드론 폭 1.0 m. 착륙하러 내려가기 직전까지)" if len(gap) else "- 두 드론 사이 거리를 재지 못함",
            f"- 비행: {a.policy} + 안전장치. 서로 피하기: {a.peer}. 통로는 규칙. 위치와 속도는 시뮬레이터 참값", "",
            "| 드론 | 도착 | 걸린 시간 | 예상 | 통로 기다림 | 물체와 가장 가까웠던 거리 | 난 거리 (정책 / 규칙) | 중단 |", "|---|---|---|---|---|---|---|---|"]
    for k, (_, rows, stopped, took, waited, flown, track, _) in enumerate(results):
        near = np.nanmin(track[:, 7]) if len(track) else np.nan
        text.append(f"| Drone{k + 1} | {sum(r[1] == '도착' for r in rows)}/{len(rows)} | {took:.0f}초 | {plan[k]:.0f}초 | {waited:.0f}초 | {near:.2f} m "
                    f"| {flown.get('policy', 0):.0f} / {flown.get('gate', 0) + flown.get('rule', 0):.0f} m | {stopped or '없음'} |")
        if len(track):
            np.savetxt(out / f"track{k + 1}.csv", track, delimiter=",", fmt="%.3f", comments="", header="time_s,x,y,z,vx,vy,vz,nearest_m")
    text += ["", "| 드론 | 순서 | 지점 | 결과 | 시간 | 머문 동안 지점과의 거리 |", "|---|---|---|---|---|---|"]
    text += [f"| Drone{k + 1} | {i + 1} | {n} | {e} | {t:.0f}초 | {'' if o is None else f'{o * 100:.0f} cm'} |"
             for k, r in enumerate(results) for i, (n, e, t, o) in enumerate(r[1])]
    (out / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    draw(out / "path.png", cad, points, results, gap)
    print("\n".join(text), "\n결과:", out, "\n착륙 중...", flush=True)
    for j in jobs:
        j.join(90)
        if j.is_alive():
            j.terminate()


if __name__ == "__main__":
    main()
