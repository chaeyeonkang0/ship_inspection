import json, shutil
from pathlib import Path

lidar = {"SensorType": 6, "Enabled": True, "NumberOfChannels": 16,
         "RotationsPerSecond": 10, "PointsPerSecond": 100000, "Range": 100,
         "VerticalFOVUpper": 15, "VerticalFOVLower": -15,
         "HorizontalFOVStart": -180, "HorizontalFOVEnd": 180,
         "X": 0, "Y": 0, "Z": -0.3, "Roll": 0, "Pitch": 0, "Yaw": 0,
         "DrawDebugPoints": False, "DataFrame": "SensorLocalFrame"}
# 드론 아래 0.1 m에서 바닥까지의 거리를 재는 고도 센서. 잡음은 AirSim 기본값 (표준편차 약 0.2 m)
altimeter = {"SensorType": 5, "Enabled": True, "MinDistance": 0.2, "MaxDistance": 40,
             "X": 0, "Y": 0, "Z": 0.1, "Roll": 0, "Pitch": -90, "Yaw": 0, "DrawDebugPoints": False}
# RealSense D455: 깊이 848x480, 가로 시야각 87도. 앞 1대, 고도를 재는 아래 1대 (Cooperative UAVs와 같은 구성)
def d455(**place):
    return {"CaptureSettings": [{"ImageType": t, "Width": 848, "Height": 480, "FOV_Degrees": 87} for t in (0, 1)],
            "X": 0, "Y": 0, "Z": 0, "Roll": 0, "Pitch": 0, "Yaw": 0, **place}


cameras = {"Front": d455(X=0.3), "Down": d455(Z=0.1, Pitch=-90)}
# 언리얼 화면 아래의 작은 창. 1: 앞 카메라 깊이, 2: 아래 카메라, 3: 앞 카메라, 0: 모두 켜고 끄기
windows = [{"WindowID": i, "CameraName": camera, "ImageType": kind, "VehicleName": "Drone1", "Visible": False}
           for i, (camera, kind) in enumerate((("Front", 3), ("Down", 0), ("Front", 0)))]
settings = {"SettingsVersion": 1.2, "SimMode": "Multirotor", "SubWindows": windows,
            "Vehicles": {"Drone1": {"VehicleType": "SimpleFlight", "AutoCreate": True, "Cameras": cameras,
                                    "Sensors": {"Lidar1": lidar, "Altimeter": altimeter}}}}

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
