"""CAD에 없는 배관과 기둥을 시뮬레이터에 넣는다. 드론에게는 알려주지 않는다."""
import time
import airsim
import numpy as np
from src.sensors.scanner import FLIP, SHIP

MESH = "SM_ShipPipe"             # model/build_pipe.py로 만든 지름 1 m, 길이 1 m 원기둥 -> 스케일 = 크기(m)
TURN = {"z": (0, 0), "x": (np.pi / 2, 0), "y": (0, np.pi / 2)}      # 축 방향별 (pitch, roll)


def remove(c):
    names = c.simListSceneObjects("obs_.*")
    for n in names:
        c.simDestroyObject(n)
    for _ in range(50):
        if not c.simListSceneObjects("obs_.*"):
            return len(names)
        time.sleep(0.1)
    raise SystemExit("장애물이 지워지지 않습니다. 중지 -> 플레이 후 다시 실행하세요.")


def spawn(c, items):
    """items: [(이름, 중심 (선박 좌표 m), 지름, 길이, 축)]. 있던 장애물은 지우고 새로 놓는다."""
    remove(c)
    if MESH not in c.simListAssets():            # 없는 이름을 넘기면 언리얼이 종료될 수 있다
        raise SystemExit(f"{MESH} 모델이 없습니다. model/build_pipe.py를 확인하세요.")
    ship = c.simGetObjectPose(SHIP).position.to_numpy_array()
    tag = time.strftime("_t%H%M%S")              # 지운 이름을 바로 다시 쓰면 충돌한다
    for name, center, diameter, length, axis in items:
        pose = airsim.Pose(airsim.Vector3r(*map(float, np.array(center) * FLIP + ship)),
                           airsim.to_quaternion(*TURN[axis], 0))
        c.simSpawnObject(f"obs_{name}{tag}", MESH, pose, airsim.Vector3r(diameter, diameter, length))
