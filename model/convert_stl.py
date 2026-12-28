"""NTNU STL(m) -> OBJ(cm). Blender 없이 언리얼 4.27로 가져오기 위한 변환."""
from pathlib import Path
import numpy as np

here = Path(__file__).parent
raw = (here / "8_comp_longs_v2.stl").read_bytes()
count = int.from_bytes(raw[80:84], "little")
tri = np.frombuffer(raw[84:84 + 50 * count],
                    np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
with open(here / "SM_NTNU_BallastTank.obj", "w") as f:
    f.write("o SM_NTNU_BallastTank\n")
    for t in tri:
        axes = [i for i in range(3) if i != int(np.abs(t["n"]).argmax())]
        for p in t["v"]:
            f.write("v %.4f %.4f %.4f\n" % tuple(p * 100))
            f.write("vt %.4f %.4f\n" % tuple(p[axes]))
        f.write("vn %.5f %.5f %.5f\n" % tuple(t["n"]))
    for i in range(count):
        a = 3 * i
        f.write("f " + " ".join(f"{a+k}/{a+k}/{i+1}" for k in (1, 2, 3)) + "\n")
print("삼각형", count)
