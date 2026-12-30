"""라이다 스캔을 선박 좌표로 모아 저장한다. auto_scan.py와 keyboard_control.py가 함께 쓴다."""
import os
import sys
import time
import zipfile
from pathlib import Path
import airsim
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

NAME = os.environ.get("DRONE", "Drone1")     # 이 프로그램이 조종하는 드론. 두 대 비행(two_drones.py)은 드론마다 프로그램을 따로 띄운다
SHIP = "NTNU_BallastTank"
SPEED, CLIMB = 1.0, 0.3          # 최고 속도: 수평, 상하 (m/s). Cooperative UAVs(arXiv 2502.20326)의 드론과 같다
UNDER = 0.1                      # 드론 중심에서 아래 카메라까지 (m), depth.py와 같다
SCAN_EVERY = 0.5                 # 이만큼 움직일 때마다 스캔 저장 (m)
DENSE_EVERY = 0.09               # 촘촘한 기록: 라이다가 새로 돌 때마다 (초당 약 10장)
FLIP = np.array([1.0, -1.0, -1.0])       # NED <-> 선박 좌표
SCANS = ROOT / "data" / "scans"       # 복셀맵용
SLAM = ROOT / "data" / "slam"         # SLAM용 촘촘한 기록


def check_map(c):
    if not c.simListSceneObjects(SHIP):
        sys.exit("NTNU_BallastTank 맵이 아닙니다. 언리얼에서 그 레벨을 열고 플레이하세요.")
    if NAME not in c.listVehicles():
        sys.exit(f"{NAME}이 없습니다. 중지 -> 플레이를 다시 누르세요. (두 번째 드론: python -m src.simulator.settings --drones 2)")


def new_folder(root=SCANS):
    out = root / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    return out


def limit(v):
    """속도 [x, y, z]를 드론의 최고 속도 안으로 줄인다. 방향은 그대로 둔다."""
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v[:2]) / SPEED, abs(v[2]) / CLIMB, 1.0)


def state(c):
    """(위치, 속도), 드론 좌표(NED)"""
    k = c.getMultirotorState(NAME).kinematics_estimated
    return k.position.to_numpy_array(), k.linear_velocity.to_numpy_array()


class Scanner:
    def __init__(self, c, dense=False):
        self.c, self.dense = c, dense
        self.altimeter = None            # 촘촘한 기록에서 고도를 재는 DepthAltimeter (auto_scan.py가 넣는다)
        self.turn = 0.0                  # 날면서 도는 빠르기 (도/초). 깊이 카메라로 사방을 볼 때 쓴다
        self.gain = 0.8                  # 목표까지 남은 거리에 곱해 속도를 정한다. 작을수록 일찍 감속해 덜 지나친다
        ship = c.simGetObjectPose(SHIP).position.to_numpy_array()
        # 드론 좌표(state, 라이다)의 원점은 맵 원점과 다르다. 그 차이를 재서 보정한다
        shift = c.simGetObjectPose(NAME).position.to_numpy_array() - state(c)[0]
        self.offset = shift - ship
        self.hit_time = c.simGetCollisionInfo(NAME).time_stamp
        self.clear()

    def clear(self):
        self.points, self.poses, self.stamps, self.extra = [], [], [], []

    def to_ship(self, p):
        return (p + self.offset) * FLIP

    def motion(self):
        """(위치, 속도), 선박 좌표. 여기서는 시뮬레이터 참값이고, SLAM으로 나는 SlamScanner는 추정값을 준다."""
        p, v = state(self.c)
        return self.to_ship(p), v * FLIP

    def position(self):
        return self.motion()[0]

    def close(self):
        pass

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
        if self.dense:
            if self.stamps and time.time() - self.last < DENSE_EVERY:
                return
            here = time.time()
        else:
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
        if self.dense:                               # 아래 카메라의 고도, 기압계, 참값 속도 (채점용)
            floor = self.altimeter.check().height - UNDER    # 바닥에서 아래 카메라까지
            baro = self.c.getBarometerData("", NAME).altitude
            self.extra.append((floor, baro, *(state(self.c)[1] * FLIP)))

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
            p, v = self.motion()
            error = goal - p
            dist = np.linalg.norm(error)
            if dist < tol and np.linalg.norm(v) < 0.6:
                return
            cmd = limit(error * self.gain) * FLIP
            self.c.moveByVelocityAsync(*map(float, cmd), 0.5, yaw_mode=airsim.YawMode(True, self.turn), vehicle_name=NAME)
            if self.c.simGetCollisionInfo(NAME).time_stamp != self.hit_time:
                raise RuntimeError(f"충돌: 위치 {self.position().round(2)}")
            if record:
                self.capture()
            time.sleep(0.005 if self.dense else 0.05)
        raise RuntimeError(f"이동 시간 초과: 목표 {goal.round(2)}, 위치 {self.position().round(2)}")

    def save(self, path, comp):
        if self.points:
            extra = np.array(self.extra).reshape(-1, 5)
            sensors = dict(altimeter=extra[:, 0], barometer=extra[:, 1], velocity=extra[:, 2:]) if self.dense else {}
            np.savez(path, poses=np.array(self.poses), stamps=np.array(self.stamps),
                     compartment=np.full(len(self.poses), comp), **sensors,
                     **{f"points_{i}": p for i, p in enumerate(self.points)})
        self.clear()


def merge(folder):
    """comp_*.npz를 frames.npz 하나로 합친다. 스캔을 한 장씩 옮겨 메모리를 적게 쓴다."""
    files, info, count = sorted(folder.glob("comp_*.npz")), {}, 0
    if not files:
        return 0
    with zipfile.ZipFile(folder / "frames.npz", "w", zipfile.ZIP_STORED, allowZip64=True) as out:
        def write(name, array):
            with out.open(name + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.ascontiguousarray(array))
        for file in files:
            with np.load(file) as d:
                for i in range(len(d["poses"])):
                    write(f"points_{count}", d[f"points_{i}"])
                    count += 1
                for key in d.files:
                    if not key.startswith("points_"):
                        info.setdefault(key, []).append(d[key])
        for key, parts in info.items():
            write(key, np.concatenate(parts))
    for file in files:
        file.unlink()
    return count
