"""선박 8개 구획을 돌며 라이다로 스캔한다. NTNU_BallastTank 맵에서 플레이를 누른 뒤 실행.

  python -m src.sensors.auto_scan          8개 구획 전부
  python -m src.sensors.auto_scan 1 2      1, 2번 구획만
  python -m src.sensors.auto_scan --dense  SLAM용: 라이다와 아래 카메라로 잰 고도를 data/slam/에 기록
  python -m src.sensors.auto_scan 1 --dense --depth   깊이 카메라 2대도 함께 기록 (depth_N.npz, fuse_depth.py가 읽음)

결과: data/scans/<날짜_시각>/frames.npz  (uav_inspection의 Voxblox 입력과 같은 형식)
  points_0, points_1, ...  스캔별 점군 (센서 좌표)
  poses        (M, 4, 4)   스캔별 라이다 자세 (센서 -> 선박 좌표)
  compartment  (M,)        스캔한 구획 번호        stamps (M,)  측정 시각 ns
비행 중에는 구획마다 comp_N.npz로 저장하고, 끝나면 하나로 합친다.
좌표는 선박 기준: x 앞, y 왼쪽, z 위 (바닥이 0), 단위 m. 원본 STL과 같다.
"""
import sys
import time
import airsim
from src.sensors.depth import DepthAltimeter
from src.sensors.scanner import NAME, SCANS, SLAM, Scanner, check_map, merge, new_folder

PITCH, FIRST = 10.1, 0.1         # 구획 간격, 1번 구획 중심 x
TURN = 8.0                       # 깊이 카메라로 사방의 벽을 보려고 날면서 도는 빠르기 (도/초)
DOOR = 5.0                       # 격벽 통로 가운데 높이

# 구획 안에서 도는 경로 (구획 중심 기준 x, y, 높이). add_obstacles의 배관과 기둥 사이로도 지나갈 수 있다
RING = [(-3, -2.6), (-3, 2.6), (1, 2.6), (4, 1), (4, -2.6), (1, -2.6)]
ROUTE = ([(x, y, 0.8) for x, y in RING] + [(0, 0, 3.0), (0, 0, 7.0)]
         + [(x, y, 8.6) for x, y in RING] + [(0, 0, DOOR)])


def main():
    dense, depth = "--dense" in sys.argv, "--depth" in sys.argv
    comps = [int(a) for a in sys.argv[1:] if not a.startswith("--")] or list(range(1, 9))
    if not all(1 <= n <= 8 for n in comps):
        sys.exit("구획 번호는 1~8입니다.")
    if depth and not dense:
        sys.exit("--depth는 --dense와 함께 씁니다.")
    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    check_map(c)
    out = new_folder(SLAM if dense else SCANS)

    c.enableApiControl(True, NAME)
    c.armDisarm(True, NAME)
    if c.getMultirotorState(NAME).landed_state == airsim.LandedState.Landed:
        c.takeoffAsync(vehicle_name=NAME).join()
    s, n = Scanner(c, dense), 0
    eyes = s.altimeter = DepthAltimeter(record=depth) if dense else None
    if depth:
        s.turn, s.gain = TURN, 0.5                  # 모서리를 지나쳐 옆 물체에 닿지 않게 일찍 감속한다
    try:
        x, y, _ = s.position()
        s.go((x, y, DOOR), record=False)            # 어느 구획에 있든 통로 높이로 올라가
        s.go((x, 0, DOOR), record=False, tol=0.15)  # 가운데로 온 다음 출발
        for n in comps:
            began, xc = time.time(), FIRST + PITCH * (n - 1)
            s.go((xc, 0, DOOR), tol=0.15)
            for dx, y, h in ROUTE:
                s.go((xc + dx, y, h), tol=0.15 if (dx, y) == (0, 0) else 0.3)
            count = len(s.points)
            s.save(out / f"comp_{n}.npz", n)
            if depth:
                print(f"  깊이 영상 {eyes.save(out / f'depth_{n}.npz')}쌍")
            print(f"구획 {n} 완료: 스캔 {count}장, {time.time() - began:.0f}초", flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        print("중단:", e or "사용자가 멈춤")
        s.save(out / f"comp_{n}_partial.npz", n)
        if depth:
            eyes.save(out / f"depth_{n}.npz")
    if eyes:
        eyes.stop()
    print("착륙 중...")
    c.landAsync(timeout_sec=40, vehicle_name=NAME).join()
    c.armDisarm(False, NAME)
    c.enableApiControl(False, NAME)
    print(f"스캔 {merge(out)}장 저장:", out / "frames.npz")


if __name__ == "__main__":
    main()
