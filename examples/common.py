import sys, time
import airsim
import numpy as np

NAME = "Drone1"

def connect():
    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    if NAME not in c.listVehicles():
        sys.exit("Drone1이 없습니다. step0_settings.py 실행 후 중지 -> 플레이를 누르세요.")
    if not c.simListSceneObjects("tank_.*"):
        sys.exit("탱크가 없습니다. make_tank.py를 먼저 실행하세요.")
    c.enableApiControl(True, NAME)
    c.armDisarm(True, NAME)
    return c

def state(c):
    """(시뮬레이터 시각 s, 위치, 속도)"""
    s = c.getMultirotorState(NAME)
    k = s.kinematics_estimated
    return s.timestamp / 1e9, k.position.to_numpy_array(), k.linear_velocity.to_numpy_array()

def go(c, x, y, z, speed=1.0, on_step=None):
    """(x, y, z)로 이동. 위치 오차에 비례하는 속도 명령을 반복한다."""
    goal, end = np.array([x, y, z], float), time.time() + 60
    while time.time() < end:
        _, p, v = state(c)
        error = goal - p
        if np.linalg.norm(error) < 0.15 and np.linalg.norm(v) < 0.15:
            return
        size = np.linalg.norm(error)
        cmd = error * min(1.0, speed / max(size, 1e-6))
        c.moveByVelocityAsync(*map(float, cmd), 0.5, vehicle_name=NAME)
        if on_step:
            on_step()
        time.sleep(0.05)
    print("이동 시간 초과:", goal)

def takeoff(c):
    c.takeoffAsync(vehicle_name=NAME).join()

def finish(c):
    c.landAsync(timeout_sec=50, vehicle_name=NAME).join()
    c.armDisarm(False, NAME)
    c.enableApiControl(False, NAME)

def scan(c):
    """라이다 한 장. (측정 시각 ns, 월드 좌표 점 (N, 3))"""
    data = c.getLidarData("Lidar1", NAME)
    pts = np.array(data.point_cloud, dtype=float)
    if len(pts) < 3:
        return data.time_stamp, np.zeros((0, 3))
    pts = pts.reshape(-1, 3)
    pts = pts[np.linalg.norm(pts, axis=1) > 0.5]          # 드론 자기 몸 제외
    q, o = data.pose.orientation, data.pose.position.to_numpy_array()
    w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                  [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                  [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    return data.time_stamp, pts @ R.T + o

def tank_boxes(c):
    """실제 탱크 치수 (채점용). [(중심, 크기), ...]"""
    return [(c.simGetObjectPose(n).position.to_numpy_array(),
             c.simGetObjectScale(n).to_numpy_array())
            for n in c.simListSceneObjects("tank_.*")]

def distance_to_tank(points, boxes):
    """각 점에서 가장 가까운 탱크 표면까지의 거리."""
    best = np.full(len(points), np.inf)
    for center, size in boxes:
        q = np.abs(points - center) - size / 2
        d = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
        best = np.minimum(best, np.abs(d))
    return best

# ---------- 속도 기반 APF (uav_inspection의 wall_test.py와 같은 식) ----------
TAU = 1.0        # 명령을 따라오는 데 걸리는 시간 (s)
A_BRAKE = 1.5    # 감속도 (m/s^2), 가정값
K_D = 2.0        # 감쇠 계수

def allowed_speed(d, stop):
    """거리 d에서 stop 앞에 멈출 수 있는 최대 접근 속도."""
    room = max(d - stop, 0.0)
    return A_BRAKE * (-TAU + np.sqrt(TAU**2 + 2 * room / A_BRAKE))

def distance_apf(d, v_app, v_des, stop):
    """거리만 본다. 1 m/s일 때 stop에서 힘이 맞도록 계수를 정했다."""
    d0, d = stop + 1.5, max(d, 0.05)
    k = stop**2 / (1 / stop - 1 / d0)
    return v_des - (k * (1 / d - 1 / d0) / d**2 if d < d0 else 0.0)

def combined_apf(d, v_app, v_des, stop):
    """멈출 수 있는 속도까지만 허용하고, 넘은 만큼 더 감속한다."""
    limit = min(v_des, allowed_speed(d, stop))
    return limit - max(stop - d, 0.0) - K_D * max(v_app - limit, 0.0)

APF = {"distance": distance_apf, "combined": combined_apf}