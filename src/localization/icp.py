"""라이다만으로 드론 위치를 추정하고(SLAM ①), CAD에 맞춰 오차를 줄인다(SLAM ②). 언리얼 없이 저장된 스캔을 쓴다.

  python -m src.localization.icp                       가장 최근 촘촘한 기록 (data/slam/, auto_scan --dense)
  python -m src.localization.icp data/scans/폴더명      지정한 스캔      --count 200   앞의 200장만
  --odometry   ①도 계산한다 (기본은 ②만, 약 2분)

① odometry: 새 스캔을 지금까지 스캔으로 만든 지역 지도에 맞춘다. CAD도 참값도 쓰지 않는다.
② cad:      직전 이동량으로 예측한 다음 CAD 표면에 맞춘다 (①은 쓰지 않는다). CAD에 없는 배관의 점은 걸러진다.
            보강재가 2 m 간격이라 2 m 위아래로 틀려도 CAD에 거의 똑같이 붙는다. 그래서 드론이 그 시간에
            갈 수 없는 거리의 답은 버린다. 고도(아래 카메라의 깊이)가 기록되어 있으면 높이가 크게 다른 답에 벌점을 준다.
둘 다 점-평면 ICP이고 출발 자세만 참값으로 준다. 참값은 그 밖에는 채점에만 쓴다.
결과: results/localization/<스캔 폴더명>/  trajectory.csv, report.txt, error.png
"""
import argparse
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from src.planning.cad import surface_points

ROOT = Path(__file__).resolve().parents[2]
SCANS = ROOT / "data" / "slam"
RANGE = (0.6, 25.0)              # 쓰는 점의 거리 (m)
QUERY = 1000                     # 정합에 쓰는 점 수
LOCAL = 20.0                     # 지역 지도 반경 (m)
GATES = [0.8, 0.5, 0.3, 0.3, 0.2, 0.2, 0.15, 0.1, 0.1, 0.1]      # 반복마다 짝으로 인정하는 거리 (m)
GOOD = 0.93                      # CAD에 붙는 점의 비율(fit)이 이 이상이면 다른 출발점은 보지 않는다
TOP_SPEED, SLACK = 2.3, 0.15     # 드론의 최고 속도 (m/s)와 여유 (m): 한 스캔 사이에 움직일 수 있는 한계
ALT_UP, ALT_GATE = 0.4, 0.8      # 고도를 재는 곳(아래 카메라)에서 라이다까지의 높이, 고도와 이만큼 다르면 의심한다 (m)
SPEED_WINDOW = 0.8               # 속도를 구할 때 쓰는 최근 시간 (s)
REACH = 1.0                      # 그 한계의 최댓값 (m). 스캔을 0.5 m마다 남기므로 충분하고, 보강재 간격 2 m보다 작다


def thin(points, size):
    """size 크기 칸마다 점 하나만 남긴다."""
    key = np.floor(points / size).astype(np.int64) + 5000
    return points[np.unique(key[:, 0] * 10 ** 8 + key[:, 1] * 10 ** 4 + key[:, 2], return_index=True)[1]]


class Surface:
    """점 지도. 가까운 점을 찾아 평면(점, 법선)을 돌려준다."""

    def __init__(self, points, normals=None):
        self.points, self.normals = points.astype(np.float32), normals
        self.tree = cv2.flann_Index(self.points, dict(algorithm=1, trees=1))

    def planes(self, q, gate):
        k = 1 if self.normals is not None else 12
        i, d2 = self.tree.knnSearch(q.astype(np.float32), k, params=dict(checks=48))
        ok = d2[:, 0] < gate ** 2
        if k == 1:
            return self.points[i[:, 0]], self.normals[i[:, 0]], ok
        near, use = self.points[i].astype(float), (d2 < 1.2 ** 2)[..., None]       # 라이다 줄 여러 개에 걸치게 넓게 본다
        count = np.maximum(use.sum(1), 1)
        center = (near * use).sum(1) / count
        near = (near - center[:, None]) * use
        value, vector = np.linalg.eigh(np.einsum("nki,nkj->nij", near, near) / count[:, None])
        flat = (value[:, 0] < 0.03 ** 2) & (value[:, 1] > 0.12 ** 2)       # 평평하고, 한 줄로 늘어선 점이 아닌 곳
        return center, vector[:, :, 0], ok & flat & (count[:, 0] >= 5)


def rotation(w):
    return cv2.Rodrigues(np.asarray(w, float))[0]


def align(surface, points, pose, gates=GATES):
    """points(센서 좌표)가 surface에 붙도록 pose(센서 -> 선박)를 고친다."""
    pose = pose.copy()
    for gate in gates:
        x = points @ pose[:3, :3].T
        q, n, ok = surface.planes(x + pose[:3, 3], gate)
        if ok.sum() < 50:
            return pose, False
        x, q, n = x[ok], q[ok], n[ok]
        r = np.einsum("ij,ij->i", n, x + pose[:3, 3] - q)
        w = 1 / np.maximum(1, np.abs(r) / 0.05)                            # 크게 어긋난 점은 약하게
        J = np.c_[np.cross(x, n), n]
        step = -np.linalg.solve(J.T @ (w[:, None] * J) + 1e-6 * np.eye(6), J.T @ (w * r))
        pose[:3, :3] = rotation(step[:3]) @ pose[:3, :3]
        pose[:3, 3] += step[3:]
        if gate == gates[-1] and np.abs(step).max() < 1e-3:
            break
    return pose, True


def fit(surface, points, pose):
    """표면에 3 cm 안으로 붙은 점의 비율."""
    x = points @ pose[:3, :3].T + pose[:3, 3]
    q, n, ok = surface.planes(x, 0.3)
    return (ok & (np.abs(np.einsum("ij,ij->i", x - q, n)) < 0.03)).mean()


def moved(pose, step):
    pose = pose.copy()
    pose[:3, 3] += step
    return pose


def locate(cad, points, last, step, reach, height=None):
    """여러 출발점에서 CAD에 맞추고, 직전 위치에서 reach 안에 있는 답 중 가장 잘 붙는 것을 고른다."""
    guess = moved(last, step)
    best = (0.0, guess)                          # 쓸 만한 답이 없으면 예측을 그대로 쓴다
    offsets = [(0, 0, 0), (0, 0, 0.3), (0, 0, -0.3), -step]
    if height is not None and abs(height - guess[2, 3]) > ALT_GATE:
        offsets.append((0, 0, height - guess[2, 3]))        # 고도 센서가 말하는 높이에서도 시작해 본다
    for offset in offsets:
        pose, ok = align(cad, points, moved(guess, offset))
        off = height is not None and abs(height - pose[2, 3]) > ALT_GATE
        far = np.linalg.norm(pose[:3, 3] - last[:3, 3]) > reach
        if not ok or (far and (height is None or off)):      # 멀리 뛴 답은 고도 센서와 맞을 때만 받아들인다
            continue
        f = fit(cad, points, pose) - 0.1 * off - 0.05 * far
        if f > best[0] + 0.01:
            best = (f, pose)
        if best[0] >= GOOD:
            break
    return best


class Tracker:
    """스캔이 들어올 때마다 CAD에 맞춰 자세와 속도를 갱신한다. 저장된 스캔과 비행 중(online.py)에 함께 쓴다."""

    def __init__(self, pose, stamp):
        self.cad = Surface(*surface_points(1_500_000))
        self.rng = np.random.default_rng(0)
        self.pose, self.stamp, self.velocity = pose, stamp, np.zeros(3)
        self.past, self.heights = [(stamp, pose[:3, 3])], []

    def update(self, points, stamp, height=None):
        """points: 센서 좌표, stamp: ns, height: 아래 카메라로 잰 고도 (m). 반환: CAD에 붙은 점의 비율(fit)"""
        far = np.linalg.norm(points, axis=1)
        p = thin(points[(far > RANGE[0]) & (far < RANGE[1])].astype(float), 0.1)
        some = p[self.rng.choice(len(p), min(QUERY, len(p)), replace=False)]
        if height is not None:
            self.heights = (self.heights + [height + ALT_UP])[-5:]
        dt = (stamp - self.stamp) / 1e9
        f, self.pose = locate(self.cad, some, self.pose, self.velocity * dt, min(REACH, TOP_SPEED * dt + SLACK),
                              np.median(self.heights) if self.heights else None)
        self.stamp = stamp
        self.past = [x for x in self.past if stamp - x[0] < SPEED_WINDOW * 1e9] + [(stamp, self.pose[:3, 3])]
        t = np.array([x[0] - stamp for x in self.past]) / 1e9
        if len(t) >= 3:                              # 최근 위치들에 2차 곡선을 맞춘 지금 순간의 기울기
            self.velocity = np.polyfit(t, np.array([x[1] for x in self.past]), min(2, len(t) - 2))[-2]
        return f


class FastTracker(Tracker):
    """비행 중에 쓰는 가벼운 버전. IMU로 예측한 자세(guess)에서 시작하므로 가까운 곳만 찾는다."""
    GATES, POINTS, ACCEPT = [0.5, 0.3, 0.2, 0.15, 0.1, 0.1], 600, 0.8

    def follow(self, points, stamp, height, guess):
        far = np.linalg.norm(points, axis=1)
        p = points[(far > RANGE[0]) & (far < RANGE[1])].astype(float)
        p = thin(p[self.rng.choice(len(p), min(4000, len(p)), replace=False)], 0.1)
        some = p[self.rng.choice(len(p), min(self.POINTS, len(p)), replace=False)]
        best = (0.0, guess)
        for start in (guess, moved(guess, (0, 0, 0.3)), moved(guess, (0, 0, -0.3)), self.pose):
            pose, ok = align(self.cad, some, start, self.GATES)
            f = fit(self.cad, some, pose) if ok else 0.0
            f -= 0.1 * (abs(height + ALT_UP - pose[2, 3]) > 1.2) + 0.3 * (np.linalg.norm(pose[:3, 3] - guess[:3, 3]) > 0.8)
            if f > best[0] + 0.01:
                best = (f, pose)
            if best[0] >= self.ACCEPT:
                break
        self.pose, self.stamp = best[1], stamp
        return best[0]


def run(folder, method, count):
    """저장된 모든 스캔의 자세를 추정한다. 반환: 자세, 속도, fit(cad만), 스캔당 ms"""
    cv2.setNumThreads(1)
    with np.load(folder / "frames.npz") as d:
        first, stamps = d["poses"][0].astype(float), d["stamps"][:count]
        alt = d["altimeter"] if "altimeter" in d.files else [None] * len(stamps)
        poses, speeds, fits, clock = [first], [np.zeros(3)], [1.0], 0.0
        track = Tracker(first, stamps[0]) if method == "cad" else None
        rng, seen = np.random.default_rng(0), np.zeros((0, 3))
        for i in range(len(stamps)):
            points = d[f"points_{i}"].astype(float)
            began = time.perf_counter()
            if track and i:
                fits.append(track.update(points, stamps[i], alt[i]))
                poses.append(track.pose)
                speeds.append(track.velocity)
            elif not track:
                far = np.linalg.norm(points, axis=1)
                p = thin(points[(far > RANGE[0]) & (far < RANGE[1])], 0.1)
                if i:
                    guess = moved(poses[-1], poses[-1][:3, 3] - poses[-2][:3, 3] if i > 1 else np.zeros(3))
                    near = seen[np.linalg.norm(seen - guess[:3, 3], axis=1) < LOCAL]
                    poses.append(align(Surface(near), p[rng.choice(len(p), min(QUERY, len(p)), replace=False)], guess)[0])
                    speeds.append((poses[-1][:3, 3] - poses[-2][:3, 3]) / max((stamps[i] - stamps[i - 1]) / 1e9, 1e-3))
                seen = thin(np.r_[seen, p @ poses[-1][:3, :3].T + poses[-1][:3, 3]], 0.3)
            clock += time.perf_counter() - began
    return np.array(poses), np.array(speeds), np.array(fits), clock / len(stamps) * 1000


def score(name, est, speeds, truth, true_speeds, ms):
    error = np.linalg.norm(est[:, :3, 3] - truth[:, :3, 3], axis=1)
    turn = np.einsum("nij,nij->n", est[:, :3, :3], truth[:, :3, :3])
    angle = np.degrees(np.arccos(np.clip((turn - 1) / 2, -1, 1)))
    speed = np.linalg.norm(speeds - true_speeds, axis=1)
    line = (f"{name:9s} 위치 오차 RMSE {np.sqrt((error ** 2).mean()):6.3f} m  최대 {error.max():6.3f} m  끝 {error[-1]:6.3f} m   "
            f"각도 최대 {angle.max():5.2f} 도   속도 오차 RMSE {np.sqrt((speed ** 2).mean()):5.3f} m/s   "
            f"0.3 m 넘은 스캔 {(error > 0.3).sum()}장   {ms:4.0f} ms/장")
    print(line, flush=True)
    return error, line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--count", type=int)
    ap.add_argument("--odometry", action="store_true")
    a = ap.parse_args()
    folders = [Path(a.folder)] if a.folder else sorted(p.parent for p in SCANS.glob("*/frames.npz"))
    if not folders or not (folders[-1] / "frames.npz").exists():
        sys.exit("스캔이 없습니다. python -m src.sensors.auto_scan --dense를 먼저 실행하세요.")
    folder = folders[-1].resolve()
    print("스캔:", folder)
    with np.load(folder / "frames.npz") as d:
        truth, stamps, comp = (d[k][:a.count] for k in ("poses", "stamps", "compartment"))
        true_speeds = d["velocity"][:a.count] if "velocity" in d.files else np.gradient(truth[:, :3, 3], stamps / 1e9, axis=0)
    results = {m: run(folder, m, a.count) for m in (["odometry"] if a.odometry else []) + ["cad"]}
    out = ROOT / "results" / "localization" / folder.name
    out.mkdir(parents=True, exist_ok=True)
    length = np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1).sum()
    lines = [f"스캔 {len(truth)}장, 이동 거리 {length:.0f} m"]
    print(lines[0])
    names = {"odometry": ("LiDAR odometry", "#f47230"), "cad": ("Aligned to CAD", "#257de0")}
    table, header, errors = [(stamps - stamps[0]) / 1e9, comp, truth[:, :3, 3]], "time_s,compartment,true_x,true_y,true_z", {}
    for name, (poses, speeds, fits, ms) in results.items():
        errors[name], line = score(name, poses, speeds, truth, true_speeds, ms)
        lines.append(line)
        table += [poses[:, :3, 3], errors[name], speeds] + ([fits] if name == "cad" else [])
        header += "".join(f",{name}_{c}" for c in ("x", "y", "z", "error", "vx", "vy", "vz")) + (",cad_fit" if name == "cad" else "")
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savetxt(out / "trajectory.csv", np.column_stack(table), delimiter=",", fmt="%.4f", comments="", header=header)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 7))
    top.plot(truth[:, 0, 3], truth[:, 1, 3], color="#999999", lw=4, label="Truth")
    for name, (poses, *_) in results.items():
        top.plot(poses[:, 0, 3], poses[:, 1, 3], color=names[name][1], lw=1.4, label=names[name][0])
    top.set(xlabel="x (m)", ylabel="y (m)", title="Path from above")
    top.set_aspect("equal")
    top.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    s = np.r_[0, np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1).cumsum()]
    for name, error in errors.items():
        bottom.plot(s[1:], error[1:] * 100, color=names[name][1], label=names[name][0])
    bottom.set(xlabel="Distance flown (m)", ylabel="Position error (cm, log scale)", yscale="log", ylim=(0.1, None))
    bottom.legend(frameon=False)
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "error.png", dpi=120)
    print("결과:", out)


if __name__ == "__main__":
    main()
