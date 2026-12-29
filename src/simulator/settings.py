import json, shutil
from pathlib import Path

lidar = {"SensorType": 6, "Enabled": True, "NumberOfChannels": 16,
         "RotationsPerSecond": 10, "PointsPerSecond": 100000, "Range": 100,
         "VerticalFOVUpper": 15, "VerticalFOVLower": -15,
         "HorizontalFOVStart": -180, "HorizontalFOVEnd": 180,
         "X": 0, "Y": 0, "Z": -0.3, "Roll": 0, "Pitch": 0, "Yaw": 0,
         "DrawDebugPoints": False, "DataFrame": "SensorLocalFrame"}
# RealSense D455 3대: 가로 시야각 87도. Z는 아래가 +, Pitch -90은 바로 아래다.
#   Front   앞. 벽 확인: 컬러 + 깊이
#   Down    아래쪽 몸체 가운데. 바닥과 보강재 확인: 컬러 + 깊이
#   Height  아래쪽 몸체 뒤쪽. 고도 측정 전용: 깊이만 (Cooperative UAVs와 같은 방식, sensors/depth.py). 레이저 거리 센서는 쓰지 않는다
# 깊이는 424x240 (D455가 지원하는 작은 크기. 848x480은 받는 동안 라이다가 초당 1.6장으로 느려진다)
def d455(photo=(848, 480), **place):
    sizes = {0: photo, 1: (424, 240)}
    return {"CaptureSettings": [{"ImageType": t, "Width": w, "Height": h, "FOV_Degrees": 87} for t, (w, h) in sizes.items()],
            "X": 0, "Y": 0, "Z": 0, "Roll": 0, "Pitch": 0, "Yaw": 0, **place}


cameras = {"Front": d455(X=0.3), "Down": d455((1280, 720), Z=0.1, Pitch=-90), "Height": d455(X=-0.15, Z=0.1, Pitch=-90)}
# 언리얼 화면 아래의 작은 창. 1: 앞 카메라 깊이, 2: 아래 카메라, 3: 앞 카메라, 0: 모두 켜고 끄기
windows = [{"WindowID": i, "CameraName": camera, "ImageType": kind, "VehicleName": "Drone1", "Visible": False}
           for i, (camera, kind) in enumerate((("Front", 3), ("Down", 0), ("Front", 0)))]
settings = {"SettingsVersion": 1.2, "SimMode": "Multirotor", "SubWindows": windows,
            "Vehicles": {"Drone1": {"VehicleType": "SimpleFlight", "AutoCreate": True, "Cameras": cameras,
                                    "Sensors": {"Lidar1": lidar}}}}

home = Path.home()
folders = [home / "Documents", home / "OneDrive" / "Documents", home / "OneDrive" / "문서"]
found = [f / "AirSim" for f in folders if (f / "AirSim" / "settings.json").exists()]
for folder in found or [home / "Documents" / "AirSim"]:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "settings.json"
    if path.exists():
        shutil.copy(path, folder / "settings_old.json")     # 원래 설정 보관
    path.write_text(json.dumps(settings, indent=2))
    print("저장:", path)

# 문서 폴더 경로에 한글이 있으면 AirSim이 설정을 못 읽으므로 엔진 폴더에도 저장한다 (AirSim이 먼저 읽는 위치)
engine = Path(r"C:\UE_4.27\Engine\Binaries\Win64")
if engine.exists():
    path = engine / "settings.json"
    path.write_text(json.dumps(settings, indent=2))
    print("저장:", path)
