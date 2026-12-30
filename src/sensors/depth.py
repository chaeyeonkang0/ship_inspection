"""깊이 카메라(RealSense D455를 본뜬 Front, Down, Height)의 영상을 빨리 받고, Height로 고도를 잰다.

airsim 파이썬 클라이언트의 simGetImages는 848x480 깊이 한 장에 약 14초가 걸린다. 받은 조각마다 처음부터 다시 풀기 때문이다.
여기서는 같은 요청을 직접 보내고, 답이 다 온 다음 한 번만 푼다.
"""
import os
import select
import socket
import multiprocessing
import threading
import time
from collections import deque
import cv2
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
JUMP = 0.2                               # 카메라 거리의 변화가 IMU의 상하 움직임과 이보다 다르면 밑의 물체가 바뀐 것으로 본다 (m)
ALPHA, BETA = 0.7, 0.25                  # 카메라와 다를 때 높이, 상하 속도를 고치는 비율
FASTEST = 0.6                            # 드론이 낼 수 있는 상하 속도의 한계 (m/s). 명령은 0.3까지만 준다
STEADY = 0.1                             # 카메라로 잰 속도가 두 번 연달아 이 안으로 같으면 일정한 속도로 본다 (m/s)
LEVELING = 0.5                           # 가속도(중력)로 기울기를 고치는 빠르기 (1/초)
FOV, SEEN = 87.0, 20.0                    # 고도용 카메라의 가로 시야각 (도), 쓰는 깊이의 한계 (m)
DEEPEST, THICK = 0.05, 0.1               # 바닥을 찾기 시작하는 곳: 깊은 쪽 5%, 바닥으로 묶는 두께 (±m)
FLIP = np.array([1.0, -1.0, -1.0])       # 몸체 (앞, 오른쪽, 아래) -> (앞, 왼쪽, 위)

def below(depth):
    """아래 카메라에서 밑의 표면까지 거리: 다섯 곳(가운데와 네 귀퉁이 쪽)의 가운뎃값들의 가운뎃값 (Cooperative UAVs VII-B)."""
    h, w = depth.shape
    r = max(h // 24, 1)
    spots = [(h // 2, w // 2)] + [(int(h * a), int(w * b)) for a in (0.25, 0.75) for b in (0.25, 0.75)]
    return float(np.median([np.median(depth[y - r:y + r + 1, x - r:x + r + 1]) for y, x in spots]))


def floor(depth, up):
    """아래 카메라에서 바닥까지의 수직 거리 (m). 영상 전체에서 가장 깊은 쪽에 모인 면을 바닥으로 본다.
    다섯 곳만 보면(below) 높은 곳에서 벽이나 배관에 걸리지만, 이렇게 하면 바로 밑에 물체가 있어도 옆으로 보이는 바닥을 잰다.
    up: 몸체 좌표로 본 위쪽 (IMU로 구한 기울기). 바닥이 전혀 안 보이면 물체까지의 거리가 나오고, 그것은 Level이 거른다."""
    h, w = depth.shape
    v, u = np.mgrid[:h:2, :w:2]
    z, focal = depth[::2, ::2], w / 2 / np.tan(np.radians(FOV) / 2)
    ok = (z > 0.02) & (z < SEEN)
    if ok.sum() < 100:
        return below(depth)
    # 아래를 보는 카메라: 영상의 위쪽이 몸체 앞, 오른쪽이 몸체 오른쪽, 깊이가 몸체 아래
    deep = -np.stack([-(v - h / 2 + 0.5) / focal * z, (u - w / 2 + 0.5) / focal * z, z], -1)[ok] @ up
    level = np.quantile(deep, 1 - DEEPEST)
    for _ in range(6):
        level = np.median(deep[np.abs(deep - level) < THICK])
    return float(level)


class Level:
    """바닥에서 드론 중심까지의 높이. 아래 카메라의 깊이와 IMU를 합친다 (Cooperative UAVs VII-B의 상보 필터).

    IMU: 가속도와 회전 속도를 쌓아 상하 속도와 그 사이의 높이를 구한다. 혼자 두면 오차가 쌓이므로 카메라로 계속 고친다.
    카메라: 거리의 변화가 IMU의 상하 움직임과 맞으면 그 값을 믿는다. 크게 다르면 보강재나 배관 위로 온 것으로 보고 그 차이를 더해 준다.
    카메라 거리가 드론이 낼 수 있는 일정한 속도로 계속 변하면, 물체가 아니라 IMU의 속도가 틀린 것으로 보고 되돌린다.
    논문에 없는 값(JUMP부터 LEVELING까지)은 이 프로젝트에서 정했다."""

    def __init__(self):
        self.height, self.speed, self.shift = None, 0.0, 0.0
        self.R, self.time, self.seen, self.past = np.diag(FLIP), None, None, deque(maxlen=2000)
        self.last, self.raw, self.doubt, self.tilts = None, None, None, deque(maxlen=2000)

    def imu(self, stamp, force, turn):
        """stamp: ns, force: 가속도계 값 (m/s2), turn: 회전 속도 (rad/s). 몸체 좌표"""
        dt = 0.0 if self.time is None else (stamp - self.time) / 1e9
        if self.time is not None and dt <= 0:
            return
        force, turn = np.asarray(force, float), np.asarray(turn, float)
        self.time, (force_before, turn_before) = stamp, self.last or (force, turn)
        self.last = force, turn
        if self.height is None or dt > 0.5:              # 시작 전이거나 오래 끊겼으면 이어 붙이지 않는다
            return
        force, turn = (force + force_before) / 2, (turn + turn_before) / 2      # 띄엄띄엄 읽히므로 두 값의 평균을 쓴다
        self.R = self.R @ cv2.Rodrigues(turn * dt)[0]
        up = self.R @ force
        tilt = np.cross(up / max(np.linalg.norm(up), 1e-6), (0.0, 0.0, 1.0))
        self.R = cv2.Rodrigues(tilt * LEVELING * dt)[0] @ self.R
        self.tilts.append((stamp, self.R[2]))
        a = up[2] - 9.81
        self.height += self.speed * dt + a * dt ** 2 / 2
        self.speed = float(np.clip(self.speed + a * dt, -FASTEST, FASTEST))
        self.past.append((stamp, self.height))

    def up(self, stamp):
        """stamp(ns)에 몸체에서 본 위쪽"""
        return min(self.tilts, key=lambda x: abs(x[0] - stamp))[1] if self.tilts else self.R[2]

    def camera(self, stamp, distance):
        """stamp: 찍은 시각 ns, distance: 아래 카메라에서 바닥까지 (m), floor()의 값"""
        raw = distance + UNDER
        if self.height is None:
            self.height, self.seen, self.raw = raw, stamp, raw
            return
        guess = self.height
        if self.past:                                    # 영상은 늦게 오므로 찍은 순간의 높이와 비교한다
            t, h = np.array(self.past).T
            guess = np.interp(stamp, t, h)
        rate, before, self.raw = (raw - self.raw) / max((stamp - self.seen) / 1e9, 0.05), self.shift, raw
        if raw <= guess - JUMP and not (self.shift and abs(raw + self.shift - guess) < JUMP):
            if self.doubt and abs(rate) < FASTEST and abs(rate - self.doubt[1]) < STEADY:
                self.shift, self.speed, self.doubt = self.doubt[0], rate, None       # 물체가 아니라 IMU가 틀렸다
                late = raw + self.shift + rate * ((self.time or stamp) - stamp) / 1e9
                self.height, self.seen = late, stamp
                self.past = deque([(stamp, raw + self.shift), (max(self.time or stamp, stamp + 1), late)], maxlen=2000)
                return
            self.doubt = (self.doubt[0] if self.doubt else before, rate)
        else:
            self.doubt = None
        if raw > guess - JUMP:
            self.shift = 0.0                             # 바닥이 보인다. 바닥보다 깊은 곳은 없으므로 더 멀게 재면 추정이 낮은 것이다
        elif not (self.shift and abs(raw + self.shift - guess) < JUMP):
            self.shift = guess - raw                     # 밑의 물체가 바뀌었다
        gap = raw + self.shift - guess
        alpha = 1.0 if gap > JUMP else ALPHA             # 많이 낮았으면 바로 올리고, 속도는 건드리지 않는다
        self.height += alpha * gap
        if gap <= JUMP:
            self.speed += BETA * gap / max((stamp - self.seen) / 1e9, 0.2)
        self.past = deque(((t, h + alpha * gap) for t, h in self.past), maxlen=2000)
        self.seen = stamp


def imu_values(answer):
    """getImuData의 답 -> (시각 ns, 가속도, 회전 속도)"""
    return answer["time_stamp"], *(np.array([answer[k][a + "_val"] for a in "xyz"]) for k in ("linear_acceleration", "angular_velocity"))


def read_imu(pipe, port):
    """IMU만 읽는 프로세스. 비행 프로그램이 라이다를 푸는 동안 밀리면 순간적으로 튄 값을 길게 쌓게 되므로 따로 돈다."""
    link, batch, last, sent = DepthCamera(port), [], 0, time.time()
    try:
        while not pipe.poll():
            sample = imu_values(link.call("getImuData", "", NAME))
            if sample[0] != last:
                last = sample[0]
                batch.append(sample)
            if batch and time.time() - sent > 0.02:
                pipe.send(batch)
                batch, sent = [], time.time()
    except (EOFError, OSError):
        pass


class DepthAltimeter(threading.Thread):
    """고도용 카메라(Height)의 깊이로 고도를 계속 잰다. 비행과 라이다를 막지 않게 따로 돈다. 바닥 근처에서 시작해야 한다.

    distance  카메라에서 바닥까지 (m), 이번 영상만으로 잰 값      under  밑에 있는 표면까지 (m). 물체 위면 물체까지      height  바닥에서 드론 중심까지 (m)
    IMU는 별도 프로세스가 읽어 보낸다. record=True면 앞, 아래 카메라의 깊이도 RECORD초마다 모아 둔다."""
    REST, RECORD, STEP = 0.15, 1.5, 4                    # 쉬는 시간, 기록 간격 (초), 기록할 때 남기는 픽셀 간격

    def __init__(self, record=False):
        super().__init__(daemon=True)
        self.camera, self.level, self.record = DepthCamera(), Level(), record
        self.images, self.times, self.lock, self.count = [], [], threading.Lock(), 0
        self.running, self.error, self.saved, self.log, self.moves = True, None, 0.0, [], []
        self.pipe, end = multiprocessing.Pipe()
        self.reader = multiprocessing.Process(target=read_imu, args=(end, int(os.environ.get("AIRSIM_PORT", 41451))), daemon=True)
        self.reader.start()
        if not self.pipe.poll(20):
            raise RuntimeError("IMU를 읽지 못했습니다.")
        self.felt = time.time()
        self.measure()
        self.feeler = threading.Thread(target=self.feel, daemon=True)
        self.feeler.start()
        self.start()

    @property
    def height(self):
        return self.level.height

    def feel(self):
        """IMU를 계속 읽어 카메라 영상 사이의 높이를 잇는다."""
        try:
            while self.running:
                if not self.pipe.poll(0.1):
                    if time.time() - self.felt > 5:
                        raise RuntimeError("IMU가 5초 넘게 오지 않음")
                    continue
                batch, self.felt = self.pipe.recv(), time.time()
                with self.lock:
                    for sample in batch:
                        self.level.imu(*sample)
                        if self.record:
                            self.moves.append((sample[0], *sample[1], *sample[2]))
        except Exception as e:
            self.error = e

    def measure(self):
        both = self.record and time.time() - self.saved > self.RECORD
        depth = self.camera.read(*(("Front", "Down", "Height") if both else ("Height",)))
        with self.lock:
            up = self.level.up(self.camera.stamps[-1])
        self.distance, self.under = floor(depth[-1], up), below(depth[-1])
        with self.lock:
            self.level.camera(self.camera.stamps[-1], self.distance)
            if self.record:
                self.log.append((self.camera.stamps[-1], self.distance, self.under))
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
            log, moves, self.log, self.moves = self.log, self.moves, [], []
        if images:
            np.savez_compressed(path, front=np.array([i[0] for i in images]), down=np.array([i[1] for i in images]), stamps=np.array(times),
                                level_stamps=np.array([x[0] for x in log]), level=np.array([x[1] for x in log]), spots=np.array([x[2] for x in log]),
                                imu_stamps=np.array([x[0] for x in moves]), imu=np.array([x[1:] for x in moves]))
        return len(images)

    def stop(self):
        self.running = False
        try:
            self.pipe.send("stop")
        except OSError:                                  # 이미 끝났다
            pass
        self.join(20)
        self.feeler.join(5)
        self.reader.join(5)
