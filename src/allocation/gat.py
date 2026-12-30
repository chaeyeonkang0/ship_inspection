"""GAT로 지점을 드론 2대에 나눈다. 구조와 학습법은 Cooperative UAVs(arXiv 2502.20326) VII-F절을 따른다. 언리얼은 필요 없다.

  python -m src.allocation.gat                         model/points.csv를 드론 2대에 나눈다 (학습한 신경망 사용)
  python -m src.allocation.gat --points 내파일.csv --start1 0.1 0 3 --start2 0.1 -2 3
  python -m src.allocation.gat --train --minutes 20    무작위 문제로 학습한다
  python -m src.allocation.gat --test                  학습에 쓰지 않은 문제에서 단순한 방법들과 비교한다

그래프: 드론 2대와 남은 지점이 점이고, 모두 서로 잇는다. 선의 값은 충돌 없이 가는 시간이다.
드론이 지점에 닿을 때마다 GAT가 그 드론의 다음 지점을 하나 고른다. 자기 자신을 고르면 그 드론은 그만 난다.
보상: 맡은 지점 +1 - 늘어난 전체 시간 / 20초 - 0.1 x 늘어난 거리 / 10 m.  통로에서 기다리면 전체 시간이 늘어난다.
논문과 다른 점: 지점 수가 바뀌어도 되게 지점마다 점수를 매긴다. 선은 거리 대신 시간이고, 통로에서 기다릴 시간도 입력한다.
  critic은 지점마다 점수를 내고 정책의 확률로 평균한다. 충돌 벌점 대신 통로를 한 대씩 지나게 정해 둔다.
결과: results/allocation/
"""
import argparse
import copy
import json
import time
import numpy as np
import torch
from torch import nn
from src.allocation import visits as V

OUT, NET = V.ROOT / "results" / "allocation", V.ROOT / "data" / "allocation"
WIDTH, HEADS, INPUTS = 64, 5, 7          # 논문: 64차원, 2층, 헤드 5개
UNIT, FAR = 20.0, 10.0                   # 시간(s)과 거리(m)를 나누는 값
MOST, ENVS, BATCH, MEMORY = 14, 128, 256, 60_000
RATE, SOFT, SMOOTH, EXPLORE = 3e-4, 0.005, 0.2, 0.05


def look(f):
    """이번에 고를 드론이 보는 그래프. 반환: 점의 값 (B, N, 7), 고를 수 있는 자리 (B, N), 있는 점 (B, N), 도착 정보"""
    b, k = f.b, f.turn
    me, peer = f.at[b, k], f.at[b, 1 - k]
    now, idle = f.free[b, k], f.off[b, 1 - k]
    mine, theirs = f.arrivals(k), f.arrivals(1 - k)[0]
    x = np.zeros((*f.left.shape, INPUTS), np.float32)
    x[..., 0] = f.left                                                     # 논문의 [방문함, 나, 동료]
    x[b, me, 1] = 1
    x[b, peer, 2] = ~idle
    x[..., 3] = np.where(f.left, (mine[0] - now[:, None]) / UNIT, 0)       # 내가 닿을 때까지 (통로에서 기다리는 시간 포함)
    x[..., 4] = np.where(f.left & ~idle[:, None], (theirs - now[:, None]) / UNIT, 0)
    x[..., 5] = np.where(idle, 0, (f.free[b, 1 - k] - now) / UNIT)[:, None]    # 동료의 지금 할 일이 끝날 때까지
    x[..., 6] = f.left.sum(1)[:, None] / 10
    can = f.left.copy()
    can[b, me] = ~idle                                                     # 동료가 이미 그만뒀으면 나는 그만둘 수 없다
    node = f.left.copy()
    node[b, me] = True
    node[b[~idle], peer[~idle]] = True
    return x, can, node, me, mine


class Layer(nn.Module):
    """GATConv: 이웃마다 주의 점수를 매기고 그 비율로 정보를 모은다. 선의 값도 점수에 들어간다."""
    def __init__(self, each=16):
        super().__init__()
        self.each = each
        self.key, self.out = nn.Linear(WIDTH, HEADS * each, bias=False), nn.Linear(HEADS * each, WIDTH)
        self.a, self.b = (nn.Parameter(torch.randn(HEADS, each) * 0.2) for _ in range(2))
        self.edge = nn.Linear(2, HEADS)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, h, e, node):
        w = self.key(h).view(*h.shape[:2], HEADS, self.each)
        s = (w * self.a).sum(-1)[:, :, None] + (w * self.b).sum(-1)[:, None] + self.edge(e)      # (B, 받는 점, 주는 점, 헤드)
        s = nn.functional.leaky_relu(s, 0.2).masked_fill(~node[:, None, :, None], -1e9).softmax(2)
        return self.norm(h + nn.functional.leaky_relu(self.out(torch.einsum("bijh,bjhc->bihc", s, w).flatten(2)), 0.01))


class Gat(nn.Module):
    """자리마다 값 하나. actor에서는 고를 점수, critic에서는 그 자리를 골랐을 때 앞으로 받을 보상이다."""
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(nn.Linear(INPUTS, WIDTH), nn.LayerNorm(WIDTH), nn.LeakyReLU())
        self.layers = nn.ModuleList([Layer(), Layer()])
        self.last = nn.Sequential(nn.Linear(3 * WIDTH + INPUTS, WIDTH), nn.LeakyReLU(), nn.Linear(WIDTH, 1))

    def forward(self, x, e, node, me):
        """x, node, me는 있는 점만 앞으로 모은 것이다 (crop)."""
        h = self.first(x)
        for layer in self.layers:
            h = layer(h, e, node)
        mine = h[torch.arange(len(h)), me][:, None].expand_as(h)
        all_ = ((h * node[..., None]).sum(1) / node.sum(1, keepdim=True))[:, None].expand_as(h)
        return self.last(torch.cat([h, mine, all_, x], -1))[..., 0]


def edges(pos):
    """모든 자리 사이의 시간. V.travel과 같은 식을 torch로 쓴 것"""
    a, b = pos[:, :, None], pos[:, None]
    ca, cb = (torch.round((p[..., 0] - V.FIRST) / V.PITCH) for p in (a, b))
    n, way = (cb - ca).abs(), torch.where(cb >= ca, 1.0, -1.0)
    def leg(dx, dy, dz):
        return torch.maximum(torch.sqrt(dx ** 2 + dy ** 2) / V.FLAT, dz.abs() / V.CLIMB) + V.SETTLE
    def gate(p, c, w):
        return leg(V.FIRST + V.PITCH * (c + w / 2) - w * V.SIDE - p[..., 0], V.GATE[0] - p[..., 1], V.GATE[1] - p[..., 2])
    d = b - a
    t = torch.where(n > 0, gate(a, ca, way) + gate(b, cb, -way) + n * V.CROSS + (n - 1) * V.NEXT, leg(*d.unbind(-1)))
    return torch.stack([t / UNIT, (n == 0).float()], -1)


def crop(s):
    """끝난 지점을 빼고 있는 점만 앞으로 모아 계산을 줄인다. order: 원래 자리 번호"""
    order = (~s["node"]).to(torch.int8).argsort(dim=1, stable=True)[:, :int(s["node"].sum(1).max())]
    out = {k: s[k].gather(1, order) for k in ("node", "can")}
    out |= {k: s[k].gather(1, order[..., None].expand(-1, -1, s[k].shape[2])) for k in ("x", "pos")}
    return out | dict(me=(order == s["me"][:, None]).int().argmax(1), e=edges(out["pos"]), order=order)


def run(net, c):
    return net(c["x"], c["e"], c["node"], c["me"])


def logits(net, s):
    """자리마다 고를 점수. 고를 수 없는 자리는 아주 작은 값"""
    c = crop(s)
    return torch.full(s["can"].shape, -1e9).scatter(1, c["order"], run(net, c).masked_fill(~c["can"], -1e9))


def pack(f):
    x, can, node, me, mine = look(f)
    return {k: torch.from_numpy(np.asarray(v)) for k, v in dict(x=x, pos=f.pos.astype(np.float32), can=can, node=node, me=me).items()}, mine


def solve(actor, pos, here, tries=1, seed=0):
    """GAT가 고른 순서대로 끝까지 진행한다. tries > 1이면 확률대로 여러 번 뽑아 가장 빠른 것을 쓴다. 반환: Fleet, 드론마다 순서"""
    torch.manual_seed(seed)
    many = lambda a: np.repeat(a, tries, 0)
    f = V.Fleet(many(pos), many(here))
    routes, first = [[[], []] for _ in f.b], np.arange(len(f.b)) % tries == 0
    with torch.no_grad():
        while not f.done.all():
            s, mine = pack(f)
            y = logits(actor, s)
            pick = y.argmax(1)
            if tries > 1:                                # 첫 번째는 가장 높은 점수대로 고른 것이다
                pick = torch.where(torch.from_numpy(first), pick, torch.distributions.Categorical(logits=y).sample())
            pick, k, live = pick.numpy(), f.turn, ~f.done
            for i in np.flatnonzero(live & (pick != f.at[f.b, k])):
                routes[i][k[i]].append(int(pick[i]))
            f.step(pick, mine)
    best = f.span.reshape(-1, tries).argmin(1) + np.arange(len(pos)) * tries
    return f, best, [routes[i] for i in best]


def reward(got, dt, far):
    return got - dt / UNIT - 0.1 * far / FAR


def train(minutes, seed, name, threads):
    """twin critic, 늦은 actor 갱신, 다음 행동에 섞는 잡음은 TD3와 같다."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor, critics = Gat(), nn.ModuleList([Gat(), Gat()])
    actor_old, critics_old = copy.deepcopy(actor), copy.deepcopy(critics)
    opt_a, opt_c = torch.optim.Adam(actor.parameters(), RATE), torch.optim.Adam(critics.parameters(), RATE)
    exam = V.make(np.random.default_rng(777), 300, MOST)            # 고르는 용도의 문제. 시험 문제와는 다르다
    base = V.nearest(V.Fleet(*exam)).span.mean()
    f = V.Fleet(*V.make(rng, ENVS, MOST))
    now, mine = pack(f)
    memory = {k + t: torch.zeros((MEMORY, *v.shape[1:]), dtype=v.dtype) for t in "01" for k, v in now.items()}
    memory |= dict(pick=torch.zeros(MEMORY, dtype=torch.long), r=torch.zeros(MEMORY), done=torch.zeros(MEMORY))
    began, count, updates, games, log, best = time.time(), 0, 0, 0, [], np.inf
    NET.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rounds = 0
    while time.time() - began < minutes * 60:
        for group in (*opt_a.param_groups, *opt_c.param_groups):    # 끝으로 갈수록 학습률을 줄인다
            group["lr"] = RATE * max(0.1, 1 - (time.time() - began) / (minutes * 60))
        with torch.no_grad():
            p = logits(actor, now).softmax(1)
            even = now["can"].float()
            p = (1 - EXPLORE) * p + EXPLORE * even / even.sum(1, keepdim=True)
            pick = torch.multinomial(p, 1)[:, 0]
        choose = pick.numpy()
        r = reward((choose != f.at[f.b, f.turn]).astype(float), *f.step(choose, mine))
        over = f.done
        after, mine = pack(f)
        at = torch.arange(count, count + ENVS) % MEMORY
        for k in now:
            memory[k + "0"][at], memory[k + "1"][at] = now[k], after[k]
        memory["pick"][at], memory["r"][at] = pick, torch.from_numpy(r.astype(np.float32))
        memory["done"][at] = torch.from_numpy(over.astype(np.float32))
        count += ENVS
        if over.any():                                              # 끝난 문제는 새 문제로 바꾼다
            fresh, i = V.Fleet(*V.make(rng, int(over.sum()), MOST)), np.flatnonzero(over)
            for key in ("pos", "left", "at", "free", "off", "booked", "flown", "waited"):
                getattr(f, key)[i] = getattr(fresh, key)
            games += len(i)
            after, mine = pack(f)
        now = after
        if count < 20 * BATCH:
            continue
        for _ in range(2):
            i = torch.from_numpy(rng.integers(min(count, MEMORY), size=BATCH))
            s, s2 = ({k: memory[k + t][i] for k in now} for t in "01")
            with torch.no_grad():
                s2 = crop(s2)
                y = run(actor_old, s2)
                y = (y + (torch.randn_like(y) * SMOOTH).clamp(-0.5, 0.5)).masked_fill(~s2["can"], -1e9).softmax(1)
                q2 = torch.stack([(y * run(c, s2)).sum(1) for c in critics_old]).min(0).values
                target = memory["r"][i] + (1 - memory["done"][i]) * q2
            s = crop(s)
            took = (s["order"] == memory["pick"][i][:, None]).int().argmax(1)
            loss = sum(nn.functional.smooth_l1_loss(run(c, s)[torch.arange(BATCH), took], target) for c in critics)
            opt_c.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(critics.parameters(), 5.0); opt_c.step()
            updates += 1
            if updates % 2:
                continue
            y = run(actor, s).masked_fill(~s["can"], -1e9)
            p = y.softmax(1)
            with torch.no_grad():
                q = run(critics[0], s)
            spread = -(p * y.log_softmax(1).clamp(min=-50)).sum(1)  # 너무 일찍 하나로 굳지 않게 한다
            loss = (-(p * q).sum(1) - 0.01 * spread).mean()
            opt_a.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 5.0); opt_a.step()
            with torch.no_grad():
                for new, old in ((actor, actor_old), (critics, critics_old)):
                    for a, b in zip(new.parameters(), old.parameters()):
                        b.lerp_(a, SOFT)
        rounds += 1
        if rounds % 300 == 0:
            span = solve(actor, *exam)[0].span.mean()
            log.append(dict(minutes=(time.time() - began) / 60, games=games, updates=updates, span=float(span), nearest=float(base)))
            print(f"{log[-1]['minutes']:5.1f}분  문제 {games}개  갱신 {updates}  전체 시간 {span:.1f}초 (가까운 곳부터: {base:.1f}초)", flush=True)
            if span < best:                                         # 논문처럼 검증 성적이 가장 좋은 것을 남긴다
                best = span
                torch.save(actor.state_dict(), NET / f"{name}.pt")
            (OUT / f"{name}_train.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


def load(name):
    actor = Gat()
    actor.load_state_dict(torch.load(NET / f"{name}.pt", weights_only=True))
    return actor.eval()


def test(name, count, sizes):
    """학습에 쓰지 않은 자리로 만든 문제에서 비교한다. 같은 문제를 모든 방법이 푼다."""
    actor, rows, spans = load(name), [], {}
    for size in sizes:
        pos, here = V.make(np.random.default_rng(9000 + size), count, size, test=True, size=size)
        near = V.nearest(V.Fleet(pos, here))
        halves = [V.split(p, h) for p, h in zip(pos, here)]
        one, _, routes = solve(actor, pos, here)
        many, best, _ = solve(actor, pos, here, 64)
        near_routes = follow_nearest(pos, here)
        found = [min((V.search(p, h, r) for r in (a, b)), key=lambda r: V.follow(p[None], h[None], V.pack([r], size)).span[0])
                 for p, h, a, b in zip(pos, here, halves, near_routes)]
        f_split, f_found = (V.follow(pos, here, V.pack(r, size)) for r in (halves, found))
        got = {"nearest": (near.span, near), "split": (f_split.span, f_split), "gat": (one.span, one), "gat64": (many.span[best], None), "search": (f_found.span, f_found)}
        for r in routes:
            assert sorted(r[0] + r[1]) == list(range(2, 2 + size))      # 빠진 지점과 두 번 가는 지점이 없는지
        spans[size] = {k: v[0].tolist() for k, v in got.items()}
        for k, (s, f) in got.items():
            rows.append((size, k, s.mean(), (s / f_found.span - 1).mean() * 100, (s < near.span - 0.05).mean() * 100,
                         f.flown.sum(1).mean() if f else np.nan, f.waited.sum(1).mean() if f else np.nan))
            print("%3d개 %-8s 전체 %6.1f초  search보다 %+5.1f%%  nearest보다 빠른 문제 %3.0f%%  거리 %5.0f m  기다림 %4.1f초" % rows[-1], flush=True)
    return rows, spans


def follow_nearest(pos, here):
    f, routes = V.Fleet(pos, here), [[[], []] for _ in pos]
    while not f.done.all():
        k, got, live = f.turn, f.arrivals(f.turn), ~f.done
        pick = np.where(f.left, got[0], np.inf).argmin(1)
        for i in np.flatnonzero(live):
            routes[i][k[i]].append(int(pick[i]))
        f.step(pick, got)
    return routes


def legs(f_pos, here, routes):
    """정한 순서대로 진행하며 드론마다 (지점, 출발, 도착, 떠남, 기다림)을 적는다."""
    f, rows = V.Fleet(f_pos[None], here[None]), [[], []]
    left = [list(r) for r in routes]
    while not f.done.all():
        k = int(f.turn[0])
        if not left[k]:
            f.step(np.array([f.at[0, k]]))
            continue
        j, go, waited = left[k].pop(0), f.free[0, k], f.waited[0, k]
        f.step(np.array([j]))
        rows[k].append((j, go, f.free[0, k] - V.HOLD, f.free[0, k], f.waited[0, k] - waited))
    return f, rows


def draw(path, cad, pos, names, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ("#2a6fdb", "#e07b1a")
    x0, x1 = pos[:, 0].min() - 5, pos[:, 0].max() + 5
    fig, axes = plt.subplots(3, 1, figsize=(max(9, 4 + (x1 - x0) / 4), 14), gridspec_kw=dict(height_ratios=(5, 5, 2)))
    for ax, b, name, cut in ((axes[0], 1, "y (m)", 5.0), (axes[1], 2, "z (m)", 0.0)):
        flat = np.take(cad.occupied, cad.index([0, cut, cut])[3 - b], axis=3 - b)
        ax.imshow(flat.T, origin="lower", cmap="Greys", vmax=2, interpolation="nearest",
                  extent=(V.LOW[0], V.LOW[0] + flat.shape[0] * V.VOXEL, V.LOW[b], V.LOW[b] + flat.shape[1] * V.VOXEL))
        for k, color in enumerate(colors):
            line = [pos[k]]
            for j, *_ in rows[k]:
                n, way, out, last = V.split_trip(line[-1], pos[j])
                here = V.comp_of(line[-1])
                for g in range(int(n)):
                    line += [V.gate_side(here + way * g, way), V.gate_side(here + way * (g + 1), -way)]
                line.append(pos[j])
            q = np.array(line, float)
            ax.plot(q[:, 0], q[:, b], color=color, lw=2, label=f"Drone{k + 1}")
            ax.plot(*q[0, [0, b]], "s", color=color, ms=11)
            for i, (j, *_) in enumerate(rows[k]):
                ax.plot(pos[j, 0], pos[j, b], "o", color=color, ms=9)
                ax.annotate(str(i + 1), (pos[j, 0], pos[j, b]), xytext=(7, 6), textcoords="offset points", fontsize=11, color=color, weight="bold")
        ax.set(xlim=(x0, x1), xlabel="x (m)", ylabel=name, aspect="equal")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Top view (square: start, number: visiting order)"), axes[1].set_title("Side view")
    for k, color in enumerate(colors):
        for i, (j, go, come, leave, waited) in enumerate(rows[k]):
            axes[2].barh(1 - k, come - go, left=go, height=0.5, color=color, alpha=0.45)
            axes[2].barh(1 - k, leave - come, left=come, height=0.5, color=color)
            axes[2].text(come, 1 - k + 0.3, names[j - 2], fontsize=7, rotation=20)
    axes[2].set(yticks=(1, 0), yticklabels=("Drone1", "Drone2"), ylim=(-0.5, 1.9), xlabel="time (s)   light: moving, dark: at the point")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def assign(a):
    """지점 파일을 두 대에 나누고, visit_points가 읽는 파일로 저장한다."""
    points, cad = V.read_points(a.points), V.CadMap()
    pos = np.array([a.start1, a.start2] + [p for _, p in points], float)
    names, here, blocked = [n for n, _ in points], np.arange(len(pos)) > 1, cad.near(0.6)
    bad = [n for n, p in zip(["Drone1 출발", "Drone2 출발"] + names, pos) if not cad.inside(cad.index(p)) or blocked[tuple(cad.index(p))]]
    if bad:
        raise SystemExit(f"설계도의 벽이나 보강재에서 0.6 m 안이거나 탱크 밖: {', '.join(bad)}")
    p, h, size = pos[None], here[None], len(points)
    actor = load(a.name)
    near, half = follow_nearest(p, h)[0], V.split(pos, here)
    ways = {"가까운 곳부터": near, "앞뒤로 반씩": half, "GAT": solve(actor, p, h)[2][0], "GAT (64번 뽑아 가장 빠른 것)": solve(actor, p, h, 64)[2][0],
            "무작위로 바꿔 보기 (정답 어림)": min((V.search(pos, here, r) for r in (near, half)), key=lambda r: V.follow(p, h, V.pack([r], size)).span[0])}
    text = ["| 방법 | 끝나는 시간 | Drone1 | Drone2 | 난 거리 합 | 통로에서 기다림 |", "|---|---|---|---|---|---|"]
    for name, r in ways.items():
        assert sorted(r[0] + r[1]) == list(range(2, 2 + size))
        f = V.follow(p, h, V.pack([r], size))
        text.append(f"| {name} | {f.span[0]:.0f}초 | {len(r[0])}곳, {f.free[0, 0]:.0f}초 | {len(r[1])}곳, {f.free[0, 1]:.0f}초 | {f.flown.sum():.0f} m | {f.waited.sum():.0f}초 |")
    pick = "GAT" if a.once else "GAT (64번 뽑아 가장 빠른 것)"
    rows = legs(pos, here, ways[pick])[1]
    out = OUT / V.Path(a.points).stem                    # points.csv -> points/, points_all.csv -> points_all/
    out.mkdir(parents=True, exist_ok=True)
    text = [f"지점 {size}개를 드론 2대에 나눈 계산 결과 (비행 전 예상 시간)", ""] + text + ["", f"아래와 저장한 파일은 **{pick}**의 결과다."]
    for k in (0, 1):
        text += ["", f"**Drone{k + 1}**", "", "| 순서 | 지점 | 출발 | 도착 | 통로에서 기다림 |", "|---|---|---|---|---|"]
        text += [f"| {i + 1} | {names[j - 2]} | {go:.0f}초 | {come:.0f}초 | {w:.0f}초 |" for i, (j, go, come, _, w) in enumerate(rows[k])]
        lines = [f"{names[j - 2]},{pos[j, 0]:g},{pos[j, 1]:g},{pos[j, 2]:g}" for j, *_ in rows[k]]
        (out / f"drone{k + 1}.csv").write_text("\n".join(["name,x,y,z"] + lines) + "\n", encoding="utf-8")
    (out / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    draw(out / "assign.png", cad, pos, names, rows)
    print("\n".join(text), "\n결과:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=str(V.ROOT / "model" / "points.csv"))
    ap.add_argument("--start1", type=float, nargs=3, default=list(V.STARTS[0]))
    ap.add_argument("--start2", type=float, nargs=3, default=list(V.STARTS[1]))
    ap.add_argument("--once", action="store_true", help="64번 뽑지 않고, 점수가 가장 높은 지점만 차례로 고른다")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--name", default="gat")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--sizes", type=int, nargs="+", default=[6, 10, 20])
    a = ap.parse_args()
    if a.train:
        return train(a.minutes, a.seed, a.name, a.threads)
    if a.test:
        rows, spans = test(a.name, a.count, a.sizes)
        (OUT / f"{a.name}_test_{'_'.join(map(str, a.sizes))}.json").write_text(json.dumps(dict(rows=rows, spans=spans)), encoding="utf-8")
        return
    assign(a)


if __name__ == "__main__":
    main()
