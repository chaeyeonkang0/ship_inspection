"""선박 탱크 내부를 만든다. 언리얼에서 플레이를 누른 뒤 실행.

  python make_tank.py            천장이 열린 탱크 (위에서 내부를 볼 수 있음)
  python make_tank.py --closed   천장까지 막힌 탱크
  python make_tank.py --remove   탱크 삭제

좌표는 NED (z는 아래가 +), 단위 m. 드론은 탱크 안 (0, 0)에서 출발한다.
중지를 누르면 탱크도 사라지므로 플레이할 때마다 다시 실행한다.
"""
import sys
import time
import airsim

# ---------- 여기 숫자를 바꾸면 탱크 모양이 바뀐다 ----------
X0, X1 = -4.0, 12.0      # 뒤 / 앞 격벽 안쪽 면
Y0, Y1 = -5.0, 5.0       # 좌현 / 우현 벽 안쪽 면
HEIGHT = 6.0             # 바닥에서 천장까지
FLOOR = 1.02             # Blocks 맵의 바닥 높이
PLATE = 0.2              # 철판 두께
FRAMES = [0.0, 4.0, 8.0]         # 횡늑골 x 위치
FRAME_DEPTH, FRAME_THICK = 0.6, 0.15
STIFFENERS = [1.5, 3.0, 4.5]     # 종보강재 높이 (바닥 기준)
STIFF_DEPTH, STIFF_THICK = 0.25, 0.1

MESH = "1M_Cube_Chamfer"         # 한 변 1 m 정육면체 -> 스케일 = 크기(m)


def tank_parts(closed):
    """[(이름, 중심, 크기)]"""
    top = FLOOR - HEIGHT
    xc, yc, zc = (X0 + X1) / 2, (Y0 + Y1) / 2, (FLOOR + top) / 2
    lx, ly = X1 - X0 + 2 * PLATE, Y1 - Y0 + 2 * PLATE
    h = PLATE / 2
    parts = [
        # 바닥판은 지면보다 5 mm 낮게 두어 출발 전 드론과 겹치지 않게 한다
        ("tank_floor", (xc, yc, FLOOR + 0.005 + h), (lx, ly, PLATE)),
        ("tank_wall_port", (xc, Y0 - h, zc), (lx, PLATE, HEIGHT)),
        ("tank_wall_starboard", (xc, Y1 + h, zc), (lx, PLATE, HEIGHT)),
        ("tank_bulkhead_aft", (X0 - h, yc, zc), (PLATE, ly, HEIGHT)),
        ("tank_bulkhead_fore", (X1 + h, yc, zc), (PLATE, ly, HEIGHT)),
    ]
    for side, wall, inward in (("port", Y0, 1), ("starboard", Y1, -1)):
        for i, x in enumerate(FRAMES, 1):
            parts.append((f"tank_frame_{side}_{i}",
                          (x, wall + inward * FRAME_DEPTH / 2, zc),
                          (FRAME_THICK, FRAME_DEPTH, HEIGHT)))
        for i, up in enumerate(STIFFENERS, 1):
            parts.append((f"tank_stiffener_{side}_{i}",
                          (xc, wall + inward * STIFF_DEPTH / 2, FLOOR - up),
                          (X1 - X0, STIFF_DEPTH, STIFF_THICK)))
    if closed:
        parts.append(("tank_deck", (xc, yc, top - h), (lx, ly, PLATE)))
        for i, x in enumerate(FRAMES, 1):
            parts.append((f"tank_beam_{i}", (x, yc, top + FRAME_DEPTH / 2),
                          (FRAME_THICK, Y1 - Y0, FRAME_DEPTH)))
    return parts


def remove(c):
    names = c.simListSceneObjects("tank_.*")
    for name in names:
        c.simDestroyObject(name)
    for _ in range(50):
        if not c.simListSceneObjects("tank_.*"):
            return len(names)
        time.sleep(0.1)
    sys.exit("기존 탱크가 지워지지 않았습니다. 중지 -> 플레이 후 다시 실행하세요.")


def build(c, closed=False):
    # 없는 메시 이름을 넘기면 언리얼이 종료될 수 있어 먼저 확인한다
    if MESH not in c.simListAssets():
        sys.exit(f"{MESH} 메시를 찾을 수 없습니다. Blocks 맵인지 확인하세요.")
    remove(c)
    # 지운 이름을 바로 다시 쓰면 충돌하므로 실행할 때마다 다른 꼬리표를 붙인다
    tag = time.strftime("_r%H%M%S")
    names = []
    for name, center, size in tank_parts(closed):
        pose = airsim.Pose(airsim.Vector3r(*center), airsim.Quaternionr())
        names.append(c.simSpawnObject(name + tag, MESH, pose, airsim.Vector3r(*size)))
    return names


if __name__ == "__main__":
    client = airsim.MultirotorClient(timeout_value=30)
    client.confirmConnection()
    if "--remove" in sys.argv:
        print("삭제한 부재:", remove(client))
    else:
        made = build(client, closed="--closed" in sys.argv)
        print(f"탱크 완성: {X1 - X0:g} x {Y1 - Y0:g} x {HEIGHT:g} m, 부재 {len(made)}개")
