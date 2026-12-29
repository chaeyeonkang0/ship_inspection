"""깊이 카메라(RealSense D455를 본뜬 Front, Down)의 영상을 빨리 받는다.

airsim 파이썬 클라이언트의 simGetImages는 848x480 깊이 한 장에 약 14초가 걸린다. 받은 조각마다 처음부터 다시 풀기 때문이다.
여기서는 같은 요청을 직접 보내고, 답이 다 온 다음 한 번만 푼다.
"""
import os
import select
import socket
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

    def read(self, *names):
        """카메라 이름들 -> [(높이, 너비) 깊이 배열 (m)]. 여러 대를 같은 순간에 찍는다."""
        self.count += 1
        ask = [{"camera_name": n, "image_type": DEPTH, "pixels_as_float": True, "compress": False} for n in names]
        self.s.sendall(msgpack.packb([0, self.count, "simGetImages", [ask, NAME, False]], use_bin_type=False))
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
                raise TimeoutError("깊이 영상이 오지 않습니다.")
            try:
                _, number, error, answer = msgpack.unpackb(b"".join(parts), raw=False, unicode_errors="ignore", max_array_len=1 << 24)
                break
            except ValueError:                           # 아직 덜 왔다
                wait = 0.05
        if error or number != self.count:
            raise RuntimeError(f"깊이 영상 오류: {error}")
        return [np.asarray(r["image_data_float"], np.float32).reshape(r["height"], r["width"]) for r in answer]


def altitude(depth):
    """아래 카메라로 고도를 잰다: 다섯 곳(가운데와 네 귀퉁이 쪽)의 가운뎃값들의 가운뎃값 (Cooperative UAVs와 같은 방법)."""
    h, w = depth.shape
    spots = [(h // 2, w // 2)] + [(int(h * a), int(w * b)) for a in (0.25, 0.75) for b in (0.25, 0.75)]
    return float(np.median([np.median(depth[y - 20:y + 20, x - 20:x + 20]) for y, x in spots]))
