"""드론 사양을 바꾼 뒤 시험한다. 배관 있는 탱크의 1번 구획에서 플레이한 상태로 실행한다 (약 1분).

  python -m src.simulator.check_drone

1. 제자리에 떠 있을 때 흔들림   2. 1 m/s로 가다 멈추기 3번: 반응 시간 tau, 감속도 b, 멈출 때까지 간 거리
3. 앞 카메라의 깊이 영상과 아래 카메라의 사진, 고도용 카메라로 잰 고도   4. 라이다가 초당 몇 장, 몇 점 나오는지
결과: results/drone/check.json, camera.png
"""
import json
import time
import airsim
import numpy as np
from src.sensors.depth import DepthAltimeter, DepthCamera
from src.sensors.scanner import FLIP, NAME, ROOT, Scanner, check_map, state

LOW, HIGH = np.array([-3.0, 1.0, 3.0]), np.array([3.0, 1.0, 3.0])        # 왕복할 두 곳 (선박 좌표)


def fly(c, v, seconds, log=None):
    """선박 좌표의 속도 v를 계속 명령하며 (시각, 위치, 속도)를 적는다."""
    end = time.time() + seconds
    while time.time() < end:
        c.moveByVelocityAsync(*map(float, np.array(v) * FLIP), 0.5, vehicle_name=NAME)
        p, u = state(c)
        if log is not None:
            log.append((c.getMultirotorState(NAME).timestamp / 1e9, *(p * FLIP), *(u * FLIP)))
        time.sleep(0.02)


def main():
    c = airsim.MultirotorClient(timeout_value=30)
    c.confirmConnection()
    check_map(c)
    c.enableApiControl(True, NAME)
    c.armDisarm(True, NAME)
    c.takeoffAsync(vehicle_name=NAME).join()
    s, out = Scanner(c), {}
    s.go(LOW, record=False, tol=0.15)
    fly(c, (0, 0, 0), 2)
    still = []
    fly(c, (0, 0, 0), 5, still)
    still = np.array(still)
    out["hover_drift_m"] = float(np.ptp(still[:, 1:4], axis=0).max())
    out["hover_speed_max"] = float(np.linalg.norm(still[:, 4:], axis=1).max())
    runs = []
    for k in range(3):                                   # 1 m/s로 가다가 멈춘다
        way = 1 if k % 2 == 0 else -1
        go, stop = [], []
        fly(c, (way, 0, 0), 3.5, go)
        fly(c, (0, 0, 0), 3.0, stop)
        go, stop = np.array(go), np.array(stop)
        v0, t = go[-1, 4] * way, stop[:, 0] - stop[0, 0]
        v = stop[:, 4] * way
        react = float(t[np.argmax(v < 0.9 * v0)])         # 속도가 10% 줄 때까지
        slow = float(t[np.argmax(v < 0.1 * v0)])
        rise = go[:, 4] * way
        runs.append(dict(speed=float(v0), rise_63=float(go[np.argmax(rise > 0.63 * v0), 0] - go[0, 0]), tau=react,
                         b=float(0.8 * v0 / max(slow - react, 1e-3)),
                         stop_distance=float((stop[:, 1].max() - stop[0, 1]) if way > 0 else (stop[0, 1] - stop[:, 1].min())),
                         tilt_up_down=float(np.ptp(go[:, 3]))))
    out["runs"] = runs
    thrust = [[r["thrust"] for r in c.getRotorStates(NAME).rotors] for _ in range(40)]
    out["hover_thrust_min_max"] = [float(np.min(thrust)), float(np.max(thrust))]
    out["assumed_stop_distance_1mps"] = 1.0 * 1.0 + 1.0 / (2 * 1.5)
    t0, scans, sizes, last = time.time(), 0, [], 0
    while time.time() - t0 < 5:
        c.moveByVelocityAsync(0, 0, 0, 0.5, vehicle_name=NAME)
        d = c.getLidarData("Lidar1", NAME)
        if d.time_stamp != last:
            last, scans = d.time_stamp, scans + 1
            sizes.append(len(d.point_cloud) // 3)
        time.sleep(0.01)
    out["lidar_per_second"], out["lidar_points"] = scans / 5, float(np.mean(sizes))
    eyes = DepthCamera()
    t0 = time.time()
    front, = eyes.read("Front")
    out["camera_seconds"] = time.time() - t0
    out["camera_size"] = [front.shape[1], front.shape[0]]
    photo = c.simGetImages([airsim.ImageRequest("Down", airsim.ImageType.Scene, False, False)], NAME)[0]
    down = np.frombuffer(photo.image_data_uint8, np.uint8).reshape(photo.height, photo.width, 3)[..., ::-1]
    altimeter, t0 = DepthAltimeter(), time.time()
    while time.time() - t0 < 4:
        c.moveByVelocityAsync(0, 0, 0, 0.5, vehicle_name=NAME)
        time.sleep(0.1)
    out["height_true"], out["height_camera"] = float(s.position()[2]), altimeter.check().height
    out["height_per_second"] = altimeter.count / (time.time() - t0)
    altimeter.stop()
    c.landAsync(vehicle_name=NAME)
    folder = ROOT / "results" / "drone"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    fig.colorbar(ax[0].imshow(np.clip(front, 0, 10), cmap="viridis"), ax=ax[0])
    ax[1].imshow(down)
    for a, name in zip(ax, ("Front depth (m)", "Down photo")):
        a.set_title(name)
        a.axis("off")
    fig.savefig(folder / "camera.png", dpi=110)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
