"""비행 중 SLAM. 시뮬레이터의 참값 대신 센서로 구한 위치와 속도로 난다.

  라이다 + 아래 카메라의 고도 -> CAD 정합 (별도 프로세스, 초당 몇 번)  -> 정확하지만 늦은 위치
  IMU (가속도, 회전 속도)                                     -> 그 사이의 움직임
  둘을 합쳐 지금 순간의 위치와 속도를 낸다. 이 값은 다음 스캔을 맞출 때 출발점으로도 쓴다.

SlamScanner는 Scanner와 쓰는 법이 같다. 참값은 출발 자세와 채점에만 쓴다.
주의: 속도 명령을 실제로 따라가는 AirSim 내부 제어기는 여전히 시뮬레이터의 자세와 속도를 쓴다.
"""
import multiprocessing as mp
import os
import threading
import time
from collections import deque
import airsim
import numpy as np
from src.localization.icp import FastTracker, rotation
from src.sensors.depth import UNDER, DepthAltimeter
from src.sensors.scanner import FLIP, NAME, Scanner, state

PORT = int(os.environ.get("AIRSIM_PORT", 41451))
GRAVITY = np.array([0.0, 0.0, -9.81])
TO_BODY = np.array([0.0, 0.0, 0.3])      # 라이다에서 드론 중심까지 (센서 좌표, 아래가 +)
KP, KV = 0.6, 1.2                        # SLAM과 다를 때 위치, 속도를 고치는 정도
LOST_FIT, LOST_TIME = 0.5, 1.5           # 이보다 안 맞는 상태가 이 시간(s) 넘게 이어지면 위치를 잃은 것


def pump(pipe, box):
    """오는 대로 받아 box에 쌓는다. 두 프로세스가 서로 읽어 주기를 기다리다 함께 멈추는 일을 막는다."""
    def run():
        try:
            while True:
                box.append(pipe.recv())
        except (EOFError, OSError):              # 상대가 끝남
            pass
    threading.Thread(target=run, daemon=True).start()


def worker(pipe, guesses, stop):
    """라이다를 읽어 CAD에 맞추고 (시각, 점, 라이다 자세, fit)를 보낸다."""
    import cv2
    cv2.setNumThreads(2)
    c = airsim.MultirotorClient(port=PORT, timeout_value=60)
    s = Scanner(c)
    altimeter = DepthAltimeter()
    track, recent = None, deque(maxlen=300)
    pump(guesses, recent)
    while not stop.is_set():
        scan = s.read()
        if scan is None or (track and scan[0] == track.stamp):
            time.sleep(0.01)
            continue
        stamp, points, truth = scan
        if track is None:
            track = FastTracker(truth, stamp)        # 출발 자세만 참값
            pipe.send((stamp, points, truth, 1.0))
            continue
        height = altimeter.check().height - UNDER
        guess, gap = track.pose, np.inf
        end = time.time() + 0.1
        while time.time() < end:                 # 이 스캔을 찍은 순간의 IMU 예측 자세를 찾는다
            if recent and recent[-1][0] >= stamp:
                break
            time.sleep(0.005)
        for t, p, R in list(recent):
            if abs(t - stamp) < gap:
                gap, guess = abs(t - stamp), np.eye(4)
                guess[:3, :3], guess[:3, 3] = R, p - R @ TO_BODY
        fit = track.follow(points, stamp, height, guess)
        pipe.send((stamp, points, track.pose, fit))


class SlamScanner(Scanner):
    def __init__(self, c):
        super().__init__(c)
        pipe, child = mp.Pipe(False)
        far, self.guesses = mp.Pipe(False)
        self.stop = mp.Event()
        self.process = mp.Process(target=worker, args=(child, far, self.stop), daemon=True)
        self.process.start()
        child.close(), far.close()
        self.inbox = deque()
        pump(pipe, self.inbox)
        self.restart = False
        self.scan, self.good, self.errors, self.fits = None, time.time(), [], []
        if not self.wait(60):
            raise RuntimeError("SLAM이 시작되지 않았습니다.")
        stamp, points, pose, _ = self.inbox.popleft()
        self.R, self.p, self.v = pose[:3, :3], pose[:3, :3] @ TO_BODY + pose[:3, 3], np.zeros(3)
        self.time, self.history = stamp, [(stamp, self.p, self.R)]
        if self.wait(10):                        # CAD를 읽는 동안 밀린 시간을 따라잡는다
            while len(self.inbox) > 1:
                self.inbox.popleft()
            self.receive(reset=True)
        self.good = time.time()

    def wait(self, seconds):
        end = time.time() + seconds
        while not self.inbox and time.time() < end:
            time.sleep(0.01)
        return bool(self.inbox)

    def motion(self):
        """지금 순간의 (위치, 속도), 선박 좌표."""
        imu = self.c.getImuData("", NAME)
        dt = (imu.time_stamp - self.time) / 1e9
        if dt > 0.3:                             # 오래 못 읽었으면 IMU를 이어 붙이지 않고 다음 SLAM 결과로 다시 시작
            self.restart, self.good = True, time.time()      # 멈춰 있던 시간은 위치를 잃은 시간으로 세지 않는다
        elif dt > 0:
            force, turn = imu.linear_acceleration.to_numpy_array(), imu.angular_velocity.to_numpy_array()
            self.R = self.R @ rotation(turn * dt)
            a = self.R @ force + GRAVITY
            self.p = self.p + self.v * dt + a * dt ** 2 / 2
            self.v = self.v + a * dt
        if dt > 0:
            self.time = imu.time_stamp
            self.history = (self.history + [(self.time, self.p, self.R)])[-300:]
        if self.restart:                         # 쉬는 동안 밀린 결과는 버리고 가장 새것에서 다시 시작
            while len(self.inbox) > 1:
                self.inbox.popleft()
        while self.inbox:
            self.receive(reset=self.restart)
        if dt > 0:
            try:
                self.guesses.send((self.time, self.p, self.R))
            except OSError:
                raise RuntimeError("SLAM 프로세스가 꺼짐")
        if time.time() - self.good > LOST_TIME:
            raise RuntimeError(f"SLAM이 위치를 잃음: 추정 위치 {self.p.round(2)}")
        p, v = state(self.c)                     # 채점용 참값
        self.errors.append((*(self.p - self.to_ship(p)), *(self.v - v * FLIP)))
        return self.p, self.v

    def receive(self, reset=False):
        """늦게 도착한 SLAM 결과를, 그 스캔을 찍은 때의 추정값과 비교해 고친다."""
        self.scan = stamp, _, pose, fit = self.inbox.popleft()
        self.fits.append(fit)
        if fit < LOST_FIT:
            return
        self.good = time.time()
        seen = pose[:3, :3] @ TO_BODY + pose[:3, 3]
        if reset:
            self.p, self.R, self.v, self.time = seen, pose[:3, :3], np.zeros(3), stamp
            self.history, self.restart = [(stamp, self.p, self.R)], False
            return
        times = np.array([h[0] for h in self.history])
        i = int(np.abs(times - stamp).argmin())
        _, p, R = self.history[i]
        # 기록 사이의 시간 차이만큼 옮겨서 비교한다
        gap = seen - (p + self.v * (stamp - times[i]) / 1e9)
        fix = pose[:3, :3] @ R.T
        dv = KV * gap
        late = (self.time - stamp) / 1e9
        self.p, self.v = self.p + KP * gap + dv * late, self.v + dv
        u, _, vt = np.linalg.svd(fix @ self.R)
        self.R = u @ vt
        self.history = [(t, q + KP * gap, fix @ r) for t, q, r in self.history]

    def read(self):
        """SLAM이 끝난 가장 새 스캔: (시각, 점, SLAM이 구한 라이다 자세). 새것이 없으면 None."""
        self.motion()
        scan, self.scan = self.scan, None
        return scan[:3] if scan and scan[3] >= LOST_FIT else None

    def report(self):
        e = np.array(self.errors)
        where, speed = np.linalg.norm(e[:, :3], axis=1), np.linalg.norm(e[:, 3:], axis=1)
        return (f"SLAM 위치 오차 RMSE {np.sqrt((where ** 2).mean()) * 100:.1f} cm, 최대 {where.max() * 100:.1f} cm   "
                f"속도 오차 RMSE {np.sqrt((speed ** 2).mean()):.2f} m/s   SLAM {len(self.fits)}회, fit 최소 {min(self.fits):.2f}")

    def close(self):
        self.stop.set()
        self.process.join(10)
        if self.process.is_alive():
            self.process.terminate()
