"""선박 안에 CAD에 없는 배관과 기둥을 넣는다. 플레이를 누른 뒤 실행하며, 중지하면 사라진다.

  python -m src.simulator.add_obstacles            구획마다 세로 배관, 기둥, 가로 배관
  python -m src.simulator.add_obstacles --remove   지우기

배관이 저장된 맵 NTNU_BallastTank_Pipes에서는 실행할 필요가 없다 (model/build_pipe_level.py로 만든 맵).
"""
import sys
import airsim
from src.simulator.obstacles import remove, spawn
from src.sensors.scanner import check_map

# 구획 가운데 기준 (이름, (x, y, 높이), 지름, 길이, 축)
LAYOUT = [("pipe", (2.0, 3.2, 4.96), 0.3, 9.9, "z"),         # 왼쪽 벽 앞 세로 배관: 점검 경로를 막는다
          ("pillar", (2.5, -1.2, 4.96), 0.6, 9.9, "z"),      # 구획 안쪽 기둥
          ("beam", (-3.4, 0.0, 7.5), 0.25, 8.0, "y")]        # 천장 근처 가로 배관


def main():
    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    check_map(c)
    if "--remove" in sys.argv:
        return print("지운 장애물:", remove(c))
    if c.simListSceneObjects("saved_.*"):
        sys.exit("이 맵에는 배관이 이미 저장되어 있습니다.")
    items = [(f"{name}_c{n + 1}", (0.1 + 10.1 * n + x, y, z), d, length, axis)
             for n in range(8) for name, (x, y, z), d, length, axis in LAYOUT]
    spawn(c, items)
    print(f"장애물 {len(items)}개를 넣었습니다.")


if __name__ == "__main__":
    main()
