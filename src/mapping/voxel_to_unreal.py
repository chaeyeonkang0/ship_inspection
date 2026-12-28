"""복셀맵을 언리얼 레벨(콘텐츠/Ship/VoxelMap_Tank)로 만든다. 드론이 복셀로 된 선박 안을 날 수 있다.

  python -m src.mapping.voxel_to_unreal              가장 최근 복셀맵
  python -m src.mapping.voxel_to_unreal data/scans/폴더명
  --mesh-only                            voxel_map.obj만 만들고 언리얼에는 넣지 않는다

막힌 칸과 빈 칸이 맞닿은 면만 만들고, 이어진 면은 큰 사각형으로 합친다.
VoxelMap_Tank 레벨이 이미 있으면 새로 바꾼다. 에디터에서 그 레벨을 열어 두었다면 다른 레벨로 옮긴 뒤 실행한다.
"""
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from src.mapping.distance_map import latest_map

ROOT = Path(__file__).resolve().parents[2]

FREE, OCCUPIED = 1, 2
EDITOR = r"C:\UE_4.27\Engine\Binaries\Win64\UE4Editor.exe"
PROJECT = r"C:\dev\AirSim\Unreal\Environments\Blocks\Blocks.uproject"


def rectangles(mask):
    """2차원 칸들을 겹치지 않는 사각형 (a0, a1, b0, b1)로 합친다."""
    done, open_runs = [], {}
    for a in range(mask.shape[0] + 1):
        runs = set()
        if a < mask.shape[0] and mask[a].any():
            edge = np.flatnonzero(np.diff(np.r_[0, mask[a].astype(np.int8), 0]))
            runs = set(zip(edge[::2].tolist(), edge[1::2].tolist()))
        for run in [r for r in open_runs if r not in runs]:
            done.append((open_runs.pop(run), a, *run))
        for run in runs:
            open_runs.setdefault(run, a)
    return done


def build_mesh(state):
    """반환: 사각형 꼭짓점 (N, 4, 3, 칸 단위), 법선 (N, 3)"""
    quads, normals = [], []
    occ, free = state == OCCUPIED, state == FREE
    for axis in range(3):
        b, c = (axis + 1) % 3, (axis + 2) % 3        # axis, b, c 순서가 오른손 좌표
        o, f = (np.moveaxis(m, (axis, b, c), (0, 1, 2)) for m in (occ, free))
        for i in range(o.shape[0] - 1):
            for mask, sign in ((o[i] & f[i + 1], 1), (o[i + 1] & f[i], -1)):
                for b0, b1, c0, c1 in rectangles(mask) if mask.any() else ():
                    corner = [(b0, c0), (b1, c0), (b1, c1), (b0, c1)][::sign]
                    q, n = np.zeros((4, 3)), np.zeros(3)
                    q[:, axis], q[:, b], q[:, c] = i + 1, *np.array(corner).T
                    n[axis] = sign
                    quads.append(q)
                    normals.append(n)
    return np.array(quads), np.array(normals)


def write_obj(path, quads, normals):
    """quads: 선박 좌표 m -> OBJ cm"""
    with open(path, "w") as out:
        out.write("o SM_VoxelMap\n")
        for q, n in zip(quads, normals):
            axes = np.flatnonzero(n == 0)
            out.write("".join("v %.1f %.1f %.1f\nvt %.3f %.3f\n" % (*(p * 100), *p[axes]) for p in q))
            out.write("vn %d %d %d\n" % tuple(n))
        for i in range(len(quads)):
            a, k = 4 * i, i + 1
            for t in ((1, 2, 3), (1, 3, 4)):
                out.write("f " + " ".join(f"{a+j}/{a+j}/{k}" for j in t) + "\n")


def import_level(obj):
    log = obj.with_name("import.log")
    log.unlink(missing_ok=True)
    env = dict(os.environ, SHIP_OBJ=obj.as_posix(), SHIP_LEVEL="VoxelMap_Tank", SHIP_REPLACE="1",
               SHIP_MATERIAL="M_Voxel", SHIP_COLOR="0.10,0.28,0.45")
    p = subprocess.Popen(f'"{EDITOR}" "{PROJECT}" -EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities '
                         f'-ExecutePythonScript="{(ROOT / "model/build_level.py").as_posix()}" '
                         f'-unattended -nosplash -nosound -abslog="{log}"', env=env)
    print("언리얼에 넣는 중... (작은 에디터 창이 잠시 떴다가 닫힌다)", flush=True)
    result = "시간 초과"
    for _ in range(300):
        text = log.read_text("utf-8", "replace") if log.exists() else ""
        if "SHIP DONE" in text:
            result = ""
        elif "LogPython: Error" in text:
            result = "\n".join(l for l in text.splitlines() if "LogPython: Error" in l)
        elif p.poll() is None:
            time.sleep(1)
            continue
        else:
            result = "에디터가 먼저 종료됨"
        break
    time.sleep(2)
    if p.poll() is None:
        p.terminate()
    if result:
        sys.exit(f"실패: {result}\n로그: {log}")
    print("완성: 에디터에서 콘텐츠/Ship/VoxelMap_Tank 레벨을 여세요.")


def main():
    args = [a for a in sys.argv[1:] if a != "--mesh-only"]
    path = Path(args[0]).resolve() / "tsdf_map.npz" if args else latest_map()
    print("복셀맵:", path)
    with np.load(path) as d:
        state, low, voxel = d["state"], d["origin"], float(d["voxel"])
    quads, normals = build_mesh(state)
    obj = path.with_name("voxel_map.obj")
    write_obj(obj, quads * voxel + low, normals)
    print(f"막힌 칸 {(state == OCCUPIED).sum():,}개 -> 삼각형 {2 * len(quads):,}개, {obj.stat().st_size / 1e6:.0f} MB")
    if "--mesh-only" not in sys.argv:
        import_level(obj)


if __name__ == "__main__":
    main()
