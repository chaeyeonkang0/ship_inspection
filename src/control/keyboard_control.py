"""키보드로 드론을 직접 조종한다. 언리얼에서 플레이를 누른 뒤 실행하고, 언리얼 화면을 클릭한 다음 조종.

  python -m src.control.keyboard_control          조종만
  python -m src.control.keyboard_control --scan   조종하면서 라이다 스캔 저장 (data/scans/<날짜_시각>/frames.npz)
"""
import asyncio
import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes
import airsim
from src.sensors.scanner import FLIP, SHIP, Scanner, check_map, merge, new_folder

SPEED = 0.5        # 기본 속도 (m/s)
FAST = 1.0         # Shift를 누를 때 속도. 드론의 최고 속도
CLIMB = 0.3        # 상승/하강 속도 (m/s)
TURN = 45          # 회전 속도 (도/s)
STEP = 0.05        # 명령 주기 (s)
SHOW_TIME, SHOW_POINTS = 0.35, 1500      # L: 라이다 점이 보이는 시간 (s), 한 번에 그리는 점 수

HELP = """
  W / S : 앞 / 뒤          Q / E : 왼쪽 / 오른쪽 회전
  A / D : 왼쪽 / 오른쪽    Space / C : 위 / 아래
  Shift : 빠르게           X : 착륙하고 종료
  F : 드론 시점            B : 뒤따라가는 시점
  L : 라이다 점 켜기 / 끄기
  키를 떼면 제자리에 멈춘다. 언리얼 화면이 선택돼 있을 때만 움직인다.
"""
KEYS = {"space": 0x20, "shift": 0x10, **{k: ord(k.upper()) for k in "wsadqecxl"}}

user32 = ctypes.WinDLL("user32")
kernel32 = ctypes.WinDLL("kernel32")
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetAsyncKeyState.restype = ctypes.c_short
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                ctypes.POINTER(wintypes.DWORD)]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


def foreground_program():
    """지금 선택된 창의 실행 파일 이름."""
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), ctypes.byref(pid))
    handle = kernel32.OpenProcess(0x1000, False, pid.value)
    if not handle:
        return ""
    buf, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
    ok = kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size))
    kernel32.CloseHandle(handle)
    return os.path.basename(buf.value) if ok else ""


def pressed_keys():
    """눌린 키 이름들. 다른 창에서 타이핑할 때는 빈 집합."""
    if foreground_program().lower() != "ue4editor.exe":
        return set()
    return {name for name, code in KEYS.items() if user32.GetAsyncKeyState(code) & 0x8000}


def command(keys):
    """눌린 키 -> (앞, 오른쪽, 아래 속도, 회전 속도). 드론이 보는 방향 기준."""
    speed = FAST if "shift" in keys else SPEED
    axis = lambda plus, minus: (plus in keys) - (minus in keys)
    return (float(speed * axis("w", "s")), float(speed * axis("d", "a")),
            float(CLIMB * axis("c", "space")), float(TURN * axis("e", "q")))


class LidarView:
    """라이다가 지금 본 점을 언리얼 화면에 그린다. 그리는 데 0.2초쯤 걸려서, 조종이 늦어지지 않게 따로 돈다."""
    def __init__(self):
        self.on, self.held = False, False
        threading.Thread(target=self.run, daemon=True).start()

    def update(self, pressed):
        if pressed and not self.held:            # 누르고 있어도 한 번만 바뀐다
            self.on = not self.on
        self.held = pressed

    def run(self):
        asyncio.set_event_loop(asyncio.new_event_loop())         # AirSim 연결은 스레드마다 따로 있어야 한다
        c = airsim.MultirotorClient(timeout_value=60)
        scanner, ship = Scanner(c), c.simGetObjectPose(SHIP).position.to_numpy_array()
        while True:
            time.sleep(STEP)
            scan = scanner.read() if self.on else None
            if scan is None:
                continue
            pts = scan[1][::max(len(scan[1]) // SHOW_POINTS, 1)]
            world = (pts @ scan[2][:3, :3].T + scan[2][:3, 3]) * FLIP + ship
            c.simPlotPoints([airsim.Vector3r(*map(float, p)) for p in world], [0.0, 1.0, 0.2, 1.0], 6, SHOW_TIME)


def main():
    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    name = c.listVehicles()[0]
    scanning = "--scan" in sys.argv
    if scanning:
        check_map(c)
    c.enableApiControl(True, name)
    c.armDisarm(True, name)
    print("이륙 중...")
    c.takeoffAsync(vehicle_name=name).join()
    print(HELP)
    scanner = Scanner(c) if scanning else None
    view = LidarView() if c.simListSceneObjects(SHIP) else None      # 선박 맵에서만 된다
    shown, hold = 0, None        # hold: 유지할 고도
    try:
        while True:
            keys = pressed_keys()
            if "x" in keys:
                break
            vx, vy, vz, turn = command(keys)
            k = c.getMultirotorState(name).kinematics_estimated
            p = k.position
            if vz:
                hold = None
            else:                            # 위/아래 키를 떼면 그 고도를 유지한다
                if hold is None and abs(k.linear_velocity.z_val) < 0.15:
                    hold = p.z_val
                if hold is not None:
                    vz = float(max(-0.3, min(0.3, 1.5 * (hold - p.z_val))))
            c.moveByVelocityBodyFrameAsync(vx, vy, vz, 0.5, yaw_mode=airsim.YawMode(True, turn),
                                           vehicle_name=name)
            if scanner:
                scanner.capture()
            if view:
                view.update("l" in keys)
            if time.time() - shown > 0.5:
                extra = f"  스캔 {len(scanner.points)}장" if scanner else ""
                extra += f"  라이다 {'켜짐' if view.on else '꺼짐'}" if view else ""
                print(f"\r  앞뒤 {p.x_val:6.1f}  좌우 {p.y_val:6.1f}  높이 {-p.z_val:5.1f} m{extra}   ",
                      end="", flush=True)
                shown = time.time()
            time.sleep(STEP)
    except KeyboardInterrupt:
        pass
    finally:                                 # 중간에 플레이가 꺼져도 스캔은 남긴다
        if scanner and scanner.points:
            out = new_folder()
            scanner.save(out / "comp_0.npz", 0)      # 0: 손으로 조종해 스캔한 것
            print(f"\n스캔 {merge(out)}장 저장:", out / "frames.npz")
    print("\n착륙 중...")
    c.landAsync(timeout_sec=30, vehicle_name=name).join()
    c.armDisarm(False, name)
    c.enableApiControl(False, name)
    print("종료")


if __name__ == "__main__":
    main()
