"""깊이 카메라(RealSense D455를 본뜬 Front, Down, Height)의 영상을 빨리 받고, Height로 고도를 잰다.

airsim 파이썬 클라이언트의 simGetImages는 848x480 깊이 한 장에 약 14초가 걸린다. 받은 조각마다 처음부터 다시 풀기 때문이다.
여기서는 같은 요청을 직접 보내고, 답이 다 온 다음 한 번만 푼다.
"""
import os
import select
import socket
import threading
import time
import msgpack
import numpy as np
from src.sensors.scanner import NAME

DEPTH = 1                                # airsim.ImageType.DepthPlanar
NEAR, FAR = 0.6, 6.0                     # D455가 권장하는 범위 (m)


class DepthCamera:
    def __init__(self, port=None):
        self.s = socket.create_connection(("127.0.0.1", port or int(os.environ.get("AIRSIM_PORT", 41451))), timeout=20)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.count = 0

    def call(self, method, *args):
        """AirSim에 한 번 묻고 답을 받는다."""
        self.count += 1
        self.s.sendall(msgpack.packb([0, self.count, method, list(args)], use_bin_type=False))
        parts, wait = [], 20.0
        while True:
            if select.select([self.s], [], [], wait)[0]:
                got = self.s.recv(1 << 20)
                if not got:
                    raise ConnectionError("시뮬레이터가 연결을 끊었습니다.")
                parts.append(got)
                wait = 0.004                             # 조각이 끊기면 다 왔는지 풀어 본다
                continue
            if not parts:
                raise TimeoutError("시뮬레이터가 답하지 않습니다.")
            try:
                _, number, error, answer = msgpack.unpackb(b"".join(parts), raw=False, unicode_errors="ignore", max_array_len=1 << 24)
                break
            except ValueError:                           # 아직 덜 왔다
                wait = 0.05
        if error or number != self.count:
            raise RuntimeError(f"{method} 오류: {error}")
        return answer

    def read(self, *names):
        """카메라 이름들 -> [(높이, 너비) 깊이 배열 (m)]. 여러 대를 같은 순간에 찍는다."""
        ask = [{"camera_name": n, "image_type": DEPTH, "pixels_as_float": True, "compress": False} for n in names]
        answer = self.call("simGetImages", ask, NAME, False)
        self.stamps = [r["time_stamp"] for r in answer]     # 찍은 시각 (ns). 라이다의 시각과 같은 시계
        return [np.asarray(r["image_data_float"], np.float32).reshape(r["height"], r["width"]) for r in answer]


UNDER = 0.1                              # 드론 중심에서 고도용 카메라까지 (m)
JUMP = 0.8                               # 카메라 고도가 기압계의 상하 움직임과 이보다 다르면 밑의 물체가 바뀐 것으로 본다 (m)


def below(depth):
    """아래 카메라에서 밑의 표면까지 거리: 다섯 곳(가운데와 네 귀퉁이 쪽)의 가운뎃값들의 가운뎃값 (Cooperative UAVs VII-B)."""
    h, w = depth.shape
    r = max(h // 24, 1)
    spots = [(h // 2, w // 2)] + [(int(h * a), int(w * b)) for a in (0.25, 0.75) for b in (0.25, 0.75)]
    return float(np.median([np.median(depth[y - r:y + r + 1, x - r:x + r + 1]) for y, x in spots]))


class Level:
    """바닥에서 드론 중심까지의 높이. 보강재나 배관 위를 지나 거리가 갑자기 바뀌어도 높이가 튀지 않게 한다.

    Cooperative UAVs VII-B의 방식: 상하 움직임과 맞지 않게 거리가 바뀌면 바닥이 아닌 것으로 보고 그 차이를 더해 준다.
    논문은 IMU의 상하 속도와 비교하고, 여기서는 기압계의 높이 변화와 비교한다."""

    def __init__(self):
        self.height, self.shift = None, 0.0

    def update(self, distance, baro):
        raw = distance + UNDER
        guess = raw if self.height is None else self.height + baro - self.baro
        if abs(raw - guess) < JUMP:
            self.height, self.shift = raw, 0.0           # 바닥이 보인다
        elif self.shift and abs(raw + self.shift - guess) < JUMP:
            self.height = raw + self.shift               # 아직 같은 물체 위
        else:
            self.height, self.shift = guess, guess - raw
        self.baro = baro
        return self.height


class DepthAltimeter(threading.Thread):
    """고도용 카메라(Height)의 깊이로 고도를 계속 잰다. 비행과 라이다를 막지 않게 따로 돈다. 바닥 근처에서 시작해야 한다.

    distance  카메라에서 바로 밑 표면까지 (m). 물체 위면 물체까지      height  바닥에서 드론 중심까지 (m)
    record=True면 앞, 아래 카메라의 깊이도 RECORD초마다 모아 둔다."""
    REST, RECORD, STEP = 0.15, 1.5, 4                    # 쉬는 시간, 기록 간격 (초), 기록할 때 남기는 픽셀 간격

    def __init__(self, record=False):
        super().__init__(daemon=True)
        self.camera, self.level, self.record = DepthCamera(), Level(), record
        self.images, self.times, self.lock, self.count = [], [], threading.Lock(), 0
        self.running, self.error, self.saved = True, None, 0.0
        self.measure()
        self.start()

    def measure(self):
        both = self.record and time.time() - self.saved > self.RECORD
        depth = self.camera.read(*(("Front", "Down", "Height") if both else ("Height",)))
        self.distance = below(depth[-1])
        self.height = self.level.update(self.distance, self.camera.call("getBarometerData", "", NAME)["altitude"])
        self.count, self.seen = self.count + 1, time.time()
        if both:
            half, self.saved = self.STEP // 2, time.time()
            with self.lock:
                self.images.append([d[half::self.STEP, half::self.STEP].copy() for d in depth[:2]])
                self.times.append(self.camera.stamps[:2])

    def run(self):
        try:
            while self.running:
                time.sleep(self.REST)
                self.measure()
        except Exception as e:
            self.error = e

    def check(self):
        """고도가 끊겼으면 옛 값으로 계속 날지 않게 멈춘다."""
        if self.error or time.time() - self.seen > 5:
            raise RuntimeError(f"아래 카메라의 고도가 끊겼습니다: {self.error or '5초 넘게 새 영상이 없음'}")
        return self

    def save(self, path):
        with self.lock:
            images, times, self.images, self.times = self.images, self.times, [], []
        if images:
            np.savez_compressed(path, front=np.array([i[0] for i in images]), down=np.array([i[1] for i in images]), stamps=np.array(times))
        return len(images)

    def stop(self):
        self.running = False
        self.join(20)
