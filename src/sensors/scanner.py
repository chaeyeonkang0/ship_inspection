"""라이다 스캔을 선박 좌표로 모아 저장한다. auto_scan.py와 keyboard_control.py가 함께 쓴다."""
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

NAME = "Drone1"
SHIP = "NTNU_BallastTank"
SPEED = 2.0                      # 자동 비행 최대 속도 (m/s)
SCAN_EVERY = 0.5                 # 이만큼 움직일 때마다 스캔 저장 (m)
FLIP = np.array([1.0, -1.0, -1.0])       # NED <-> 선박 좌표
SCANS = ROOT / "data" / "scans"


def check_map(c):
    if not c.simListSceneObjects(SHIP):
        sys.exit("NTNU_BallastTank 맵이 아닙니다. 언리얼에서 그 레벨을 열고 플레이하세요.")
    if NAME not in c.listVehicles():
        sys.exit("Drone1이 없습니다. 중지 -> 플레이를 다시 누르세요.")


def new_folder():
    out = SCANS / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    return out


def state(c):
    """(위치, 속도), 드론 좌표(NED)"""
    k = c.getMultirotorState(NAME).kinematics_estimated
    return k.position.to_numpy_array(), k.linear_velocity.to_numpy_array()


class Scanner:
    def __init__(self, c):
        self.c = c
        ship = c.simGetObjectPose(SHIP).position.to_numpy_array()
        # 드론 좌표(state, 라이다)의 원점은 맵 원점과 다르다. 그 차이를 재서 보정한다
        shift = c.simGetObjectPose(NAME).position.to_numpy_array() - state(c)[0]
        self.offset = shift - ship
        self.hit_time = c.simGetCollisionInfo(NAME).time_stamp
        self.clear()

    def clear(self):
        self.points, self.poses, self.stamps = [], [], []

    def to_ship(self, p):
        return (p + self.offset) * FLIP

    def position(self):
        return self.to_ship(state(self.c)[0])

    def read(self):
        """라이다 한 장: (측정 시각, 센서 좌표 점, 센서 -> 선박 4x4). 점이 없으면 None."""
        data = self.c.getLidarData("Lidar1", NAME)
        pts = np.array(data.point_cloud, np.float32)
        if len(pts) < 3:
            return None
        pts = pts.reshape(-1, 3)
        pts = pts[np.linalg.norm(pts, axis=1) > 0.5]     # 드론 자기 몸 제외
        return data.time_stamp, pts, self.lidar_pose(data.pose)

    def capture(self, scan=None):
        """SCAN_EVERY만큼 움직였으면 스캔을 저장한다. scan: 이미 읽은 것이 있으면 그것을 쓴다."""
        here = self.position()
        if self.poses and np.linalg.norm(here - self.last) < SCAN_EVERY:
            return
        scan = scan or self.read()
        if scan is None or (self.stamps and scan[0] == self.stamps[-1]):
            return
        self.last = here
        self.stamps.append(scan[0])
        self.points.append(scan[1])
        self.poses.append(scan[2])

    def lidar_pose(self, pose):
        """라이다가 기록한 자세를 선박 좌표의 4x4 행렬로 바꾼다."""
        q = pose.orientation
        w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                      [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                      [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        T = np.eye(4)
        T[:3, :3] = FLIP[:, None] * R
        T[:3, 3] = self.to_ship(pose.position.to_numpy_array())
        return T

    def go(self, goal, record=True, tol=0.3):
        goal, end = np.array(goal, float), time.time() + 90
        while time.time() < end:
            p, v = state(self.c)
            error = goal - self.to_ship(p)
            dist = np.linalg.norm(error)
            if dist < tol and np.linalg.norm(v) < 0.6:
                return
            cmd = error * min(0.8, SPEED / max(dist, 1e-6)) * FLIP
            self.c.moveByVelocityAsync(*map(float, cmd), 0.5, vehicle_name=NAME)
            if self.c.simGetCollisionInfo(NAME).time_stamp != self.hit_time:
                raise RuntimeError(f"충돌: 위치 {self.position().round(2)}")
            if record:
                self.capture()
            time.sleep(0.05)
        raise RuntimeError(f"이동 시간 초과: 목표 {goal.round(2)}, 위치 {self.position().round(2)}")

    def save(self, path, comp):
        if self.points:
            np.savez(path, poses=np.array(self.poses), stamps=np.array(self.stamps),
                     compartment=np.full(len(self.poses), comp),
                     **{f"points_{i}": p for i, p in enumerate(self.points)})
        self.clear()


def merge(folder):
    """comp_*.npz를 frames.npz 하나로 합친다."""
    files, frames, info = sorted(folder.glob("comp_*.npz")), {}, []
    for f in files:
        with np.load(f) as d:
            for i in range(len(d["poses"])):
                frames[f"points_{len(frames)}"] = d[f"points_{i}"]
            info.append((d["poses"], d["stamps"], d["compartment"]))
    if not info:
        return 0
    poses, stamps, comps = (np.concatenate(x) for x in zip(*info))
    np.savez(folder / "frames.npz", poses=poses, stamps=stamps, compartment=comps, **frames)
    for f in files:
        f.unlink()
    return len(poses)
