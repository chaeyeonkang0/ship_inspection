"""복잡한 선박 탱크의 배치를 만든다. 구획마다 배관, 사다리, 발판, 보강판이 다르게 들어간다. 언리얼은 필요 없다.

  python -m src.simulator.complex_tank       model/complex_tank.json 을 만들고 검사한 뒤 그림을 저장

언리얼 레벨 NTNU_BallastTank_Complex는 이 파일을 읽어 model/build_complex_level.py로 만든다.
드론에게는 배치를 알려 주지 않는다. 채점과 레벨 제작에만 쓴다.
물체 하나: [구획, 이름, 모양(pipe | box), 중심 x y z (선박 좌표 m), 크기, 축]
  pipe 크기 = [지름, 길이], 축 = x | y | z        box 크기 = [x, y, z], 축 = z
"""
import json
from pathlib import Path
import numpy as np
from src.planning.cad import FIRST, PITCH
from src.sensors.auto_scan import DOOR, ROUTE

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "model" / "complex_tank.json"
CLEAR = 0.8                      # 스캔 경로와 통로에서 물체까지의 최소 거리 (m)
TOP = 9.9
KINDS = ["risers", "pillar", "long_pipe", "beam", "ladder", "platform", "web", "elbow"]


def make(kind, rng):
    """구획 가운데 기준 물체 묶음 [(이름, 모양, 중심, 크기, 축)]"""
    s, e = rng.choice([-1, 1], 2)                        # 좌우, 앞뒤
    u = rng.uniform
    if kind == "risers":                                 # 나란한 세로 배관
        x, y = u(-3.5, 3.5), s * u(3.2, 3.8)
        return [("riser", "pipe", (x + i * 0.4, y, TOP / 2), (d, TOP), "z") for i, d in enumerate((0.2, 0.15, 0.25))]
    if kind == "pillar":
        return [("pillar", "pipe", (e * u(1.8, 3.2), s * u(1.2, 3.4), TOP / 2), (u(0.35, 0.6), TOP), "z")]
    if kind == "long_pipe":                              # 옆벽을 따라가는 배관과 받침
        z, y, d = u(1.8, 7.4), s * 3.6, u(0.15, 0.3)
        return [("long_pipe", "pipe", (0, y, z), (d, 9.6), "x")] + [
            ("bracket", "box", (x, s * (3.6 + 4.9) / 2, z), (0.08, 1.3, 0.08), "z") for x in (-3.2, 0.2, 3.4)]
    if kind == "beam":                                   # 가로지르는 보
        z = rng.choice([u(1.9, 2.8), u(7.1, 7.7)])
        return [("beam", "box", (e * u(1.4, 3.6), 0, z), (0.2, 9.8, 0.3), "z")]
    if kind == "ladder":                                 # 격벽에 붙은 사다리
        x, y = e * 4.25, s * u(1.9, 3.2)
        return ([("rail", "pipe", (x, y + k * 0.25, 4.9), (0.08, 9.4), "z") for k in (-1, 1)]
                + [("rung", "pipe", (x, y, 0.5 + 0.4 * i), (0.05, 0.5), "y") for i in range(22)])
    if kind == "platform":                               # 구석의 작업 발판과 다리
        z, x, y = rng.choice([2.4, 3.0, 6.9]), e * 3.6, s * 3.7
        legs = [("leg", "pipe", (x - e * 0.9, y - s * 0.6, z / 2), (0.1, z), "z")]
        return [("platform", "box", (x, y, z), (2.0, 1.4, 0.08), "z")] + legs + [
            ("handrail", "pipe", (x, y - s * 0.65, z + h), (0.06, 2.0), "x") for h in (0.5, 0.95)]
    if kind == "web":                                    # 옆벽에서 튀어나온 보강판
        return [("web", "box", (x, s * 4.2, TOP / 2), (0.06, 1.4, TOP), "z") for x in (-1.7, 1.7)]
    x, y, z = u(-3.4, 3.4), s * u(2.6, 3.3), u(2.2, 3.4)     # elbow: 바닥에서 올라와 벽으로 꺾이는 배관
    return [("elbow_up", "pipe", (x, y, z / 2), (0.25, z), "z"), ("elbow_side", "pipe", (x, (y + s * 4.9) / 2, z), (0.25, abs(s * 4.9 - y)), "y")]


def half(shape, size, axis):
    """물체를 감싸는 상자 크기의 절반"""
    if shape == "box":
        return np.array(size) / 2
    h = np.full(3, size[0] / 2)
    h["xyz".index(axis)] = size[1] / 2
    return h


def route():
    """드론이 꼭 지나야 하는 곳: 자동 스캔 경로와 통로를 잇는 직선 위의 점 (구획 가운데 기준)"""
    way = [(-PITCH / 2, 0, DOOR), (0, 0, DOOR), *ROUTE, (PITCH / 2, 0, DOOR)]
    return np.concatenate([np.linspace(a, b, 60) for a, b in zip(way[:-1], way[1:])])


def gap(points, center, h):
    return np.linalg.norm(np.maximum(np.abs(points - center) - h, 0), axis=1).min()


def build(seed=3, each=6):
    rng, way, out = np.random.default_rng(seed), route(), []
    for n in range(8):
        boxes, count = [], 0
        for kind in rng.permutation(KINDS):
            if count == each:
                break
            for _ in range(200):
                parts = make(kind, rng)
                new = [(np.array(c, float), half(shape, size, axis)) for _, shape, c, size, axis in parts]
                far = all(gap(way, c, h) > CLEAR for c, h in new)
                free = all((np.abs(c - c2) > h + h2 + 0.15).any() for c, h in new for c2, h2 in boxes)   # 다른 묶음과 겹치지 않게
                if far and free:
                    boxes += new
                    out += [[n + 1, name, shape, [round(float(v), 3) for v in np.add(c, (FIRST + PITCH * n, 0, 0))],
                             [round(float(v), 3) for v in size], axis] for name, shape, c, size, axis in parts]
                    count += 1
                    break
    return out


def load():
    return json.loads(FILE.read_text(encoding="utf-8"))


def surface(item, step=0.05):
    """물체 표면의 점 (채점용)"""
    _, _, shape, c, size, axis = item
    if shape == "box":
        h, pts = np.array(size) / 2, []
        for a in range(3):
            b, d = [k for k in range(3) if k != a]
            g = np.stack(np.meshgrid(*[np.linspace(-h[k], h[k], max(int(2 * h[k] / step), 1) + 1) for k in (b, d)]), -1).reshape(-1, 2)
            for s in (-1, 1):
                p = np.zeros((len(g), 3))
                p[:, a], p[:, b], p[:, d] = s * h[a], g[:, 0], g[:, 1]
                pts.append(p)
        return np.concatenate(pts) + c
    r, length = size[0] / 2, size[1]
    t, l = np.meshgrid(np.linspace(0, 2 * np.pi, max(int(2 * np.pi * r / step), 6), endpoint=False), np.arange(-length / 2, length / 2, step))
    k = "xyz".index(axis)
    p = np.zeros((t.size, 3))
    p[:, k], p[:, (k + 1) % 3], p[:, (k + 2) % 3] = l.ravel(), r * np.cos(t).ravel(), r * np.sin(t).ravel()
    return p + c


def main():
    items = build()
    FILE.write_text("[\n" + ",\n".join(json.dumps(i) for i in items) + "\n]\n", encoding="utf-8")
    way = route()
    print(f"물체 {len(items)}개 저장: {FILE}")
    for n in range(1, 9):
        mine = [i for i in items if i[0] == n]
        near = min(gap(way + (FIRST + PITCH * (n - 1), 0, 0), np.array(i[3]), half(*i[2:3], i[4], i[5])) for i in mine)
        print(f"  구획 {n}: {len(mine):2d}개  {', '.join(sorted({i[1] for i in mine}))}   경로와 최소 {near:.2f} m")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(16, 6))
    for ax, b, name in ((axes[0], 1, "y (m)"), (axes[1], 2, "z (m)")):
        for i in items:
            c, h = np.array(i[3]), half(i[2], i[4], i[5])
            ax.add_patch(plt.Rectangle((c[0] - h[0], c[b] - h[b]), 2 * h[0], 2 * h[b], color="#b3261e" if i[2] == "pipe" else "#257de0", alpha=0.6))
        for k in range(9):
            ax.axvline(FIRST + PITCH * (k - 0.5), color="#555555")
        ax.set(xlim=(-5.5, 76.5), ylim=((-5.2, 5.2), (0, 10))[b - 1], ylabel=name, aspect="equal")
    axes[0].set_title("Top view (red: pipes, blue: plates)")
    axes[1].set(title="Side view", xlabel="x (m)")
    fig.tight_layout()
    out = ROOT / "results" / "voxel_map"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "complex_tank_plan.png", dpi=110)


if __name__ == "__main__":
    main()
