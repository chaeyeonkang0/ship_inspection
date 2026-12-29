"""LiODOM: 설계도(CAD) 없이 라이다로 드론 위치를 추정한다. From flight to insight (MUSSOL-3D) 4.2.1절의 방법이다.

  python -m src.localization.liodom [data/slam/폴더명]      저장된 기록으로 오차를 잰다. 언리얼은 필요 없다

원본은 ROS용 C++ (github.com/emiliofidalgo/liodom, GPL-3.0)이고, 여기서는 같은 순서를 numpy로 옮겼다.
  1. 특징: 라이다 줄마다 휘어진 정도(LOAM)를 구하고, 구간마다 가장 많이 휜 점(모서리)을 고른다
  2. 첫 짐작: 직전과 같은 속도로 움직였다고 본다. IMU로 회전을, 고도(아래 카메라 + IMU)로 높이를 고친다
  3. 정합: 모서리 점에서 지도의 가까운 5점이 이루는 선까지의 거리를 줄인다 (Huber, 가까운 점에 더 큰 가중치)
  4. 지도: 최근 15장 + 칸마다 하나로 줄인 전체 지도에서 가까운 부분
매끈한 벽에 남은 라이다 줄은 드론을 따라 위아래로 같이 움직인다. 그래서 라이다만으로는 높이와 기울기를 알 수 없다.
방향(yaw)도 구획을 넘어갈 때 몇 도씩 틀어진다. 고도와 IMU가 있으면 정합하는 동안에도 높이와 회전을 그 값으로 두고, 앞뒤와 좌우만
라이다로 푼다. 논문은 첫 짐작에만 쓴다. AirSim의 IMU는 진동이 없어 실제보다 정확하므로 실제 드론에서는 다시 확인해야 한다.
출발 자세만 참값이고, 참값은 그 밖에는 채점에만 쓴다.
원본과 다른 점: 탱크가 좁아 MIN_RANGE를 3 m에서 0.6 m로, 지도 칸을 줄였다. 스캔 간격이 고르지 않아 속도에 시간을 곱한다.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from src.sensors.depth import UNDER, Level

ROOT = Path(__file__).resolve().parents[2]
LINES, REGIONS, EDGES = 16, 8, 10        # 라이다 줄, 줄마다 나누는 구간, 구간마다 고르는 점 수
MIN_RANGE, MAX_RANGE = 0.6, 75.0         # 쓰는 점의 수평 거리 (m)
SHARP, BREAK = 0.1, 0.05                 # 모서리로 보는 휜 정도, 이웃이 끊겼다고 보는 거리^2 (m2)
FRAMES, CELL, RADIUS = 15, 0.2, 20.0     # 그대로 두는 최근 스캔 수, 전체 지도의 칸 (m), 지역 지도 반경 (m)
NEAREST, HUBER = 1.0, 0.2                # 5번째 이웃까지의 거리^2 한계 (m2), Huber 기준 (m)
MOUNT = 0.3                              # 드론 중심에서 라이다까지 높이 (m)


def edges(points):
    """라이다 한 장(센서 좌표) -> 모서리 점들"""
    flat = np.hypot(points[:, 0], points[:, 1])
    ok = (flat > MIN_RANGE) & (flat < MAX_RANGE)
    points, flat = points[ok], flat[ok]
    line = np.floor((np.degrees(np.arctan2(points[:, 2], flat)) + 15) / 2 + 0.5).astype(int)
    found = []
    for k in range(LINES):
        p = points[line == k]
        if len(p) < 10 + REGIONS * 2:
            continue
        total = np.cumsum(np.r_[np.zeros((1, 3)), p], 0)
        bend = ((total[11:] - total[:-11] - 11 * p[5:-5]) ** 2).sum(1)       # 앞뒤 5점의 합 - 10 x 자신
        joined = (np.diff(p, axis=0) ** 2).sum(1) <= BREAK
        used, size = np.zeros(len(p), bool), len(bend) // REGIONS
        for r in range(REGIONS):
            start, end = size * r, size * (r + 1) if r < REGIONS - 1 else len(bend)
            count = 0
            for j in start + np.argsort(-bend[start:end]):
                if bend[j] < SHARP or count > EDGES:
                    break
                i = j + 5
                if used[i]:
                    continue
                found.append(p[i])
                count += 1
                used[i] = True
                for step in (1, -1):                     # 이어진 이웃은 다시 고르지 않는다
                    for n in range(1, 6):
                        a = i + step * n
                        if not joined[min(a, a - step)]:
                            break
                        used[a] = True
    return np.array(found).reshape(-1, 3)


class EdgeMap:
    """모서리 점의 전체 지도. CELL 크기 칸마다 점들의 평균 하나를 둔다."""

    def __init__(self):
        self.cells = {}
        self.recent = deque(maxlen=FRAMES)

    def add(self, points):
        self.recent.append(points)
        for key, p in zip(map(tuple, np.floor(points / CELL).astype(int)), points):
            total, n = self.cells.get(key, (0.0, 0))
            self.cells[key] = (total + p, n + 1)

    def near(self, where):
        mean = np.array([total / n for total, n in self.cells.values()])
        return np.concatenate([*self.recent, mean[np.linalg.norm(mean - where, axis=1) < RADIUS]])


def skew(v):
    zero = np.zeros(len(v))
    return np.stack([np.stack([zero, -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], zero, -v[:, 0]], 1), np.stack([-v[:, 1], v[:, 0], zero], 1)], 1)


def match(points, pose, area, free=range(6)):
    """모서리 점들이 지도의 선에 붙도록 자세를 고친다. 짝을 두 번 새로 찾고, 짝마다 4번 푼다 (원본과 같다).
    free: 라이다로 고칠 것. 선박 좌표의 회전 x, y, z(0~2)와 위치 x, y, z(3~5)"""
    free = list(free)
    pose, tree, used = pose.copy(), cv2.flann_Index(area.astype(np.float32), dict(algorithm=1, trees=1)), 0
    trust = 1 - (np.linalg.norm(points, axis=1) - MIN_RANGE) / (MAX_RANGE - MIN_RANGE)
    for _ in range(2):
        index, far = tree.knnSearch((points @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32), 5, params=dict(checks=64))
        group = area[index]
        off = group - group.mean(1, keepdims=True)
        value = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", off, off))
        a, b = group[:, 0], group[:, 1]
        length = np.maximum(np.linalg.norm(b - a, axis=1), 1e-9)
        ok = (far[:, 4] < NEAREST) & (value[:, 2] > 3 * value[:, 1]) & (length > 1e-3)
        used = int(ok.sum())
        if used < 10:
            return pose, used
        p, a, along, w = points[ok], a[ok], ((b - a) / length[:, None])[ok], trust[ok]
        slope = w[:, None, None] * skew(along)           # 선까지의 벡터를 위치로 미분한 것
        for _ in range(4):
            x = p @ pose[:3, :3].T
            r = np.einsum("nij,nj->ni", slope, x + pose[:3, 3] - a)
            size = np.linalg.norm(r, axis=1)
            h = np.minimum(1, HUBER / np.maximum(size, 1e-9))
            J = np.concatenate([-slope @ skew(x), slope], 2)[:, :, free]
            step = np.zeros(6)
            step[free] = -np.linalg.solve(np.einsum("n,nki,nkj->ij", h, J, J) + 1e-6 * np.eye(len(free)), np.einsum("n,nki,nk->i", h, J, r))
            pose[:3, :3] = cv2.Rodrigues(step[:3])[0] @ pose[:3, :3]
            pose[:3, 3] += step[3:]
    return pose, used


def level(pose, tilt):
    """자세의 좌우, 앞뒤 기울기를 IMU의 것(tilt: 몸체 -> 위가 z인 좌표)으로 바꾼다. 도는 방향은 그대로 둔다."""
    turn = np.eye(4)
    up_now, up_imu = pose[2, :3], tilt[2]                # 센서 좌표에서 본 위쪽
    axis = np.cross(up_imu, up_now)
    size = np.linalg.norm(axis)
    if size > 1e-9:
        turn[:3, :3] = cv2.Rodrigues(axis / size * np.arctan2(size, up_imu @ up_now))[0]
    return pose @ turn


class Liodom:
    def __init__(self, pose, stamp):
        self.pose, self.stamp, self.map = pose.astype(float), stamp, EdgeMap()
        self.speed, self.turn, self.used, self.tilt = np.zeros(3), np.zeros(3), 0, None

    def update(self, points, stamp, height=None, tilt=None):
        """points: 센서 좌표, stamp: ns, height: 바닥에서 드론 중심까지 (m), tilt: IMU로 구한 기울기 3x3. 반환: 라이다 자세"""
        corners, dt = edges(np.asarray(points, float)), (stamp - self.stamp) / 1e9
        if self.map.cells and dt > 0:
            guess = self.pose.copy()
            guess[:3, 3] += self.speed * dt
            guess[:3, :3] = cv2.Rodrigues(self.turn * dt)[0] @ guess[:3, :3]
            if tilt is not None:
                if self.tilt is not None:        # 직전 스캔부터 돈 만큼을 IMU로 안다
                    guess[:3, :3] = self.pose[:3, :3] @ self.tilt.T @ tilt
                guess = level(guess, tilt)
            if height is not None:
                guess[2, 3] = height - MOUNT * guess[2, 2]
            # 높이와 회전은 센서 값이 있으면 그대로 두고 나머지만 라이다로 푼다
            free = [k for k in range(6) if not (k == 5 and height is not None) and not (k < 3 and tilt is not None)]
            pose, self.used = match(corners, guess, self.map.near(guess[:3, 3]), free)
            self.speed = (pose[:3, 3] - self.pose[:3, 3]) / dt
            self.turn = cv2.Rodrigues(pose[:3, :3] @ self.pose[:3, :3].T)[0][:, 0] / dt
            self.pose, self.stamp = pose, stamp
        self.tilt = tilt
        if len(corners):
            self.map.add(corners @ self.pose[:3, :3].T + self.pose[:3, 3])
        return self.pose


def sensors(source, stamps):
    """기록한 아래 카메라 거리와 IMU로 라이다를 찍은 순간의 (높이, 기울기)를 구한다. 그 순간까지 들어온 값만 쓴다. IMU 기록이 없으면 None"""
    parts = {k: [] for k in ("level_stamps", "level", "imu_stamps", "imu")}
    for file in sorted(source.glob("depth_*.npz")):
        with np.load(file) as d:
            if "imu" not in d.files:
                return None
            for k in parts:
                parts[k].append(d[k])
    if not parts["imu"]:
        return None
    parts = {k: np.concatenate(v) for k, v in parts.items()}
    # 같은 시각이면 IMU, 카메라, 라이다 순서로 넣는다
    events = sorted([(t, 0, i) for i, t in enumerate(parts["imu_stamps"])] + [(t, 1, i) for i, t in enumerate(parts["level_stamps"])] +
                    [(t, 2, i) for i, t in enumerate(stamps)])
    level, heights, tilts = Level(), [], []
    for t, kind, i in events:
        if kind == 0:
            level.imu(t, parts["imu"][i, :3], parts["imu"][i, 3:])
        elif kind == 1:
            level.camera(t, parts["level"][i])
        else:
            heights.append(np.nan if level.height is None else level.height)
            tilts.append(level.R)
    heights = np.array(heights)
    heights[np.isnan(heights)] = heights[~np.isnan(heights)][0]
    return heights, tilts


def replay(source, height=True, imu=True, count=None):
    """저장된 기록을 처음부터 다시 돌린다. 반환: 자세, 스캔당 ms, 짝지은 점 수"""
    with np.load(source / "frames.npz") as d:
        stamps, first = d["stamps"][:count], d["poses"][0]
        heights, tilts = sensors(source, stamps) or (d["altimeter"][:count] + UNDER, None)      # 예전 기록은 기압계로 고친 고도뿐이다
        heights, tilts = heights if height else None, tilts if imu else None
        track, poses, used, began = Liodom(first, stamps[0]), [], [], time.perf_counter()
        for i, t in enumerate(stamps):
            poses.append(track.update(d[f"points_{i}"], t, None if heights is None else heights[i], None if tilts is None else tilts[i]))
            used.append(track.used)
    return np.array(poses), (time.perf_counter() - began) / len(stamps) * 1000, np.array(used)


def errors(poses, true):
    off = poses[:, :3, 3] - true[:, :3, 3]
    turn = np.einsum("nij,nij->n", poses[:, :3, :3], true[:, :3, :3])
    size = np.linalg.norm(off, axis=1)
    rms = lambda x: np.sqrt((x ** 2).sum(1).mean()) * 100
    return rms(off), rms(off[:, :2]), rms(off[:, 2:]), size.max() * 100, size[-1] * 100, np.degrees(np.arccos(np.clip((turn - 1) / 2, -1, 1))).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--count", type=int, help="앞의 몇 장만")
    a = ap.parse_args()
    folders = [Path(a.folder)] if a.folder else sorted(p.parent for p in (ROOT / "data" / "slam").glob("*/frames.npz"))
    if not folders:
        sys.exit("기록이 없습니다. python -m src.sensors.auto_scan 1 --dense --depth를 먼저 실행하세요.")
    source = folders[-1].resolve()
    with np.load(source / "frames.npz") as d:
        true, has_imu = d["poses"][:a.count], sensors(source, d["stamps"][:1]) is not None
    length = np.linalg.norm(np.diff(true[:, :3, 3], axis=0), axis=1).sum()
    lines = [f"비행 {length:.0f} m, 스캔 {len(true)}장", "",
             "| 방법 | 위치 오차 RMSE (cm) | 수평 RMSE (cm) | 높이 RMSE (cm) | 최대 (cm) | 끝 (cm) | 각도 최대 (도) | 한 장 (ms) |", "|---|---|---|---|---|---|---|---|"]
    print("\n".join(lines))
    for title, h, imu in (("LiODOM (라이다만)", False, False), ("LiODOM + 고도", True, False), ("LiODOM + 고도 + IMU", True, True)):
        if imu and not has_imu:
            continue
        poses, ms, used = replay(source, h, imu, a.count)
        lines.append(f"| {title} | " + " | ".join(f"{e:.1f}" for e in errors(poses, true)) + f" | {ms:.0f} |")
        print(lines[-1], f"  짝지은 점 가운뎃값 {np.median(used):.0f}", flush=True)
    out = ROOT / "results" / "liodom" / source.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
