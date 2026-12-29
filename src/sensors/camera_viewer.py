"""앞 카메라와 아래 카메라의 컬러와 깊이를 한 창에 보여 주고, 고도용 카메라로 잰 높이를 적는다. 비행에는 영향을 주지 않는다.

  python -m src.sensors.camera_viewer               플레이 상태에서 실행. 조종(keyboard_control)과 함께 켜도 된다
  python -m src.sensors.camera_viewer --save        한 장만 results/drone/viewer.png로 저장하고 끝낸다

위: 컬러, 아래: 깊이 (빨강이 가깝고 파랑이 멀다, 검정은 D455가 잴 수 없는 거리)      S: 저장, Q나 Esc: 끝내기
airsim의 simGetImages는 깊이를 받는 데 오래 걸려서 depth.py의 빠른 방법을 쓴다.
"""
import sys
import time
import cv2
import numpy as np
from src.sensors.depth import DEPTH, FAR, NEAR, DepthCamera, Level, below
from src.sensors.scanner import NAME, ROOT

SIZE = (640, 360)
TITLE = "Front / Down"


def label(image, text):
    cv2.putText(image, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(image, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    return image


def paint(depth, name):
    h, w = depth.shape
    middle = np.median(depth[h * 2 // 5:h * 3 // 5, w * 2 // 5:w * 3 // 5])
    good = (depth > NEAR) & (depth < FAR)
    color = cv2.applyColorMap((255 * np.clip((FAR - depth) / (FAR - NEAR), 0, 1)).astype(np.uint8), cv2.COLORMAP_JET)
    color[~good] = 0
    return label(cv2.resize(color, SIZE, interpolation=cv2.INTER_NEAREST),
                 f"{name} depth   center {middle:.2f} m   valid {good.mean() * 100:.0f}%")


def shot(camera, level):
    """네 장과 고도 영상을 같은 순간에 받아 한 장으로 붙인다."""
    ask = [{"camera_name": n, "image_type": t, "pixels_as_float": t == DEPTH, "compress": t != DEPTH}
           for n, t in (("Front", 0), ("Down", 0), ("Front", DEPTH), ("Down", DEPTH), ("Height", DEPTH))]
    began = time.time()
    answer = camera.call("simGetImages", ask, NAME, False)
    photos = []
    for r, name in zip(answer[:2], ("Front", "Down")):
        raw = r["image_data_uint8"]
        raw = raw.encode("latin1") if isinstance(raw, str) else bytes(raw)
        photos.append(label(cv2.resize(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), SIZE), f"{name} RGB"))
    depth = [np.asarray(r["image_data_float"], np.float32).reshape(r["height"], r["width"]) for r in answer[2:]]
    height = level.update(below(depth[2]), camera.call("getBarometerData", "", NAME)["altitude"])
    view = np.vstack([np.hstack(photos), np.hstack([paint(d, n) for d, n in zip(depth, ("Front", "Down"))])])
    bar = np.zeros((36, view.shape[1], 3), np.uint8)
    return np.vstack([label(bar, f"height {height:.2f} m   {time.time() - began:.2f} s per view")[:36], view])


def save(view):
    file = ROOT / "results" / "drone" / "viewer.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(cv2.imencode(".png", view)[1].tobytes())          # 한글이 든 경로에서도 저장된다
    print("저장:", file)


def main():
    camera, level = DepthCamera(), Level()
    if "--save" in sys.argv:
        save(shot(camera, level))
        return
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
    while True:
        view = shot(camera, level)
        cv2.imshow(TITLE, view)
        key = cv2.waitKey(100) & 0xFF
        if key == ord("s"):
            save(view)
        if key in (ord("q"), 27) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
