"""네 가지 충돌 회피 방법. uav_inspection의 src/control/wall_test.py와 같은 식이다.

입력: d 장애물까지 거리, v_app 접근 속도, v_des 가려는 속도
출력: 장애물 쪽 속도 명령 (-는 물러남)
"""
import numpy as np

D_STOP = 1.0       # 멈추고 싶은 거리 (m), 드론 중심 기준
D0 = D_STOP + 1.5  # distance, damping: 척력이 시작되는 거리 (m)
K_REP = D_STOP ** 2 / (1 / D_STOP - 1 / D0)      # 1 m/s일 때 D_STOP에서 힘이 맞는 계수
K_D = 2.0          # damping, combined: 감쇠 계수
A_BRAKE = 1.5      # velocity, combined: 가정한 감속도 (m/s^2)
TAU = 1.0          # velocity, combined: 명령을 따라오는 데 걸리는 시간 (s)


def distance_apf(d, v_app, v_des):
    d = max(d, 0.05)
    return v_des - (K_REP * (1 / d - 1 / D0) / d ** 2 if d < D0 else 0.0)


def damping_apf(d, v_app, v_des):
    return distance_apf(d, v_app, v_des) - (K_D * max(v_app, 0.0) if d < D0 else 0.0)


def allowed_speed(d):
    """D_STOP 앞에 멈출 수 있는 최대 접근 속도."""
    room = max(d - D_STOP, 0.0)
    return A_BRAKE * (-TAU + np.sqrt(TAU ** 2 + 2 * room / A_BRAKE))


def velocity_apf(d, v_app, v_des):
    return min(v_des, allowed_speed(d)) - max(D_STOP - d, 0.0)


def combined_apf(d, v_app, v_des):
    excess = max(v_app - min(v_des, allowed_speed(d)), 0.0)
    return velocity_apf(d, v_app, v_des) - K_D * excess


METHODS = {"distance": distance_apf, "damping": damping_apf,
           "velocity": velocity_apf, "combined": combined_apf}
