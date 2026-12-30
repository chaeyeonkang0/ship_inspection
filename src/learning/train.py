"""2D 탱크에서 비행 정책을 학습한다. 언리얼은 필요 없고 PyTorch(CPU)가 필요하다.

  python -m src.learning.train --hours 8         시간 안에 되는 만큼 전부 (밤새 돌리기). 다시 실행하면 이어서 한다
  python -m src.learning.train td3 velocity 0    하나만: 방법(td3 | ddpg | bc), 참조 행동(distance | velocity), 시드
  python -m src.learning.train report            모은 결과를 표와 그림으로
  python -m src.learning.train export            신경망을 fly.py가 읽는 .npz로 바꾼다

  ddpg  critic 1개, 매번 actor 갱신, 목표 행동에 잡음 없음
  td3   critic 2개 중 작은 값, 2번에 1번 actor 갱신, 목표 행동에 잡음
  bc    강화학습 없이 a*를 그대로 따라 배우는 모방 학습
보상은 1 - sum((a - a*)^2) (-1.5~1), 도착 +2, 충돌 -2.
--progress를 붙이면 목표에 가까워진 만큼 점수를 주는 보상으로 바꾼다 (a*는 약하게만 참고, none은 a* 없음).
  결과는 results/learning_progress/.
--slow를 붙이면 a* 네 가지(potential 포함)를 비교한다. 모든 a*에 목표 근처 감속을 똑같이 넣고, 보상은 기준 논문과 같다.
  결과는 results/learning_slow/. 관측, 환경, 신경망, 학습량은 모두 같다.
결과: results/learning/<방법>_<참조>_<시드>.json, 신경망은 data/learning/
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.control.reference_action import REFERENCES
from src.learning.tank_env import ACT, OBS, TankEnv, evaluate

ROOT = Path(__file__).resolve().parents[2]
PROGRESS, SLOW = "--progress" in sys.argv, "--slow" in sys.argv
FLAGS = ["--progress"] * PROGRESS + ["--slow"] * SLOW
REFS = tuple(REFERENCES) if SLOW else ("distance", "velocity")
OUT, NETS = (ROOT / top / ("learning" + "_progress" * PROGRESS + "_slow" * SLOW) for top in ("results", "data"))
ENVS, UPDATES, BATCH = 64, 16, 256       # 동시에 도는 환경, 한 걸음마다 갱신 횟수, 한 번에 배우는 경험 수
STEPS = 12000                            # 한 걸음에 경험 64개 -> 경험 77만 개, 갱신 19만 번
WARMUP, MEMORY = 200, 500_000
GAMMA, SOFT, RATE, NOISE = 0.98, 0.005, 3e-4, 0.15
CHECKS = 12                              # 학습 중 성적을 재는 횟수
TOPS = (0.5, 1.0, 2.0)


def net(inputs, outputs, *last):
    return nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, outputs), *last)


class Learner:
    def __init__(self, method, follow=0.0):
        self.method, self.count, self.follow = method, 0, follow     # follow: a*를 직접 따라 하는 항의 크기. 0이면 논문의 TD3
        self.actor = net(OBS, ACT, nn.Tanh())
        self.critics = nn.ModuleList([net(OBS + ACT, 1) for _ in range(1 if method == "ddpg" else 2)])
        self.actor_old, self.critics_old = copy.deepcopy(self.actor), copy.deepcopy(self.critics)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), RATE)
        self.opt_c = torch.optim.Adam(self.critics.parameters(), RATE)
        self.q = 0.0

    def act(self, obs):
        with torch.no_grad():
            return self.actor(torch.from_numpy(obs)).numpy()

    def learn(self, o, a, r, o2, done, advice):
        self.count += 1
        if self.method == "bc":
            loss = ((self.actor(o) - advice) ** 2).mean()
            self.opt_a.zero_grad(); loss.backward(); self.opt_a.step()
            return
        td3 = self.method == "td3"
        with torch.no_grad():
            a2 = self.actor_old(o2)
            if td3:
                a2 = (a2 + (torch.randn_like(a2) * 0.2).clamp(-0.5, 0.5)).clamp(-1, 1)
            q2 = torch.cat([c(torch.cat([o2, a2], 1)) for c in self.critics_old], 1).min(1).values
            target = r + GAMMA * (1 - done) * q2
        x = torch.cat([o, a], 1)
        loss = sum(((c(x)[:, 0] - target) ** 2).mean() for c in self.critics)
        self.opt_c.zero_grad(); loss.backward(); self.opt_c.step()
        if td3 and self.count % 2:
            return
        pi = self.actor(o)
        q = self.critics[0](torch.cat([o, pi], 1))
        self.q = q.mean().item()
        loss = -q.mean()
        if self.follow:                          # TD3+BC(Fujimoto·Gu, 2021)처럼 Q의 크기로 나눠 두 항의 크기를 맞춘다
            loss = loss / q.abs().mean().detach() + self.follow * ((pi - advice) ** 2).mean()
        self.opt_a.zero_grad(); loss.backward(); self.opt_a.step()
        with torch.no_grad():
            for new, old in ((self.actor, self.actor_old), (self.critics, self.critics_old)):
                for p, t in zip(new.parameters(), old.parameters()):
                    t.lerp_(p, SOFT)


def train(method, reference, seed, steps=STEPS):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng, env, me = np.random.default_rng(seed), TankEnv(ENVS, reference, seed, progress=PROGRESS, slow=SLOW), Learner(method)
    shapes = dict(o=OBS, a=ACT, r=0, o2=OBS, done=0, advice=ACT)
    size = min(MEMORY, steps * ENVS)
    memory = {k: torch.zeros((size, n) if n else size) for k, n in shapes.items()}
    began, curve, obs = time.time(), [], env.observe()
    for step in range(steps):
        a = rng.uniform(-1, 1, (ENVS, ACT)) if step < WARMUP else me.act(obs) + rng.normal(0, NOISE, (ENVS, ACT))
        a, advice = np.clip(a, -1, 1).astype(np.float32), env.advice()
        reward, crash, late, _ = env.step(a)
        after = env.observe()
        at = torch.arange(step * ENVS, (step + 1) * ENVS) % size
        for k, x in dict(o=obs, a=a, r=reward, o2=after, done=crash, advice=advice).items():
            memory[k][at] = torch.from_numpy(np.asarray(x, np.float32))
        env.reset(crash | late)
        obs = env.observe()
        if step >= WARMUP:
            for _ in range(UPDATES):
                i = torch.from_numpy(rng.integers(min((step + 1) * ENVS, size), size=BATCH))
                me.learn(*(memory[k][i] for k in shapes))
        if (step + 1) % max(steps // CHECKS, 1) == 0:
            r = evaluate(lambda e, o: me.act(o), 1.0, 200, seed=777)
            curve.append(dict(step=step + 1, arrive=r["arrive"], crash=r["crash"], q=me.q))
    result = dict(method=method, reference=reference, seed=seed, steps=steps, minutes=(time.time() - began) / 60, curve=curve,
                  final={str(t): evaluate(lambda e, o: me.act(o), t) for t in TOPS})
    if steps == STEPS:                           # 짧은 시험은 저장하지 않는다
        OUT.mkdir(parents=True, exist_ok=True)
        NETS.mkdir(parents=True, exist_ok=True)
        name = f"{method}_{reference}_{seed}"
        torch.save(me.actor.state_dict(), NETS / f"{name}.pt")
        (OUT / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def run_alone(job):
    """학습 하나를 별도 프로그램으로 돌린다. 하나가 메모리 부족 등으로 죽어도 나머지는 계속된다."""
    name = "_".join(map(str, job))
    for _ in range(2):                           # 실패하면 한 번 더
        p = subprocess.run([sys.executable, "-m", "src.learning.train", *map(str, job), *FLAGS], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1"})
        if p.returncode == 0:
            return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        time.sleep(20)
    raise RuntimeError(p.stderr.strip()[-300:] or f"종료 코드 {p.returncode}")


def stay_awake():
    """돌아가는 동안만 윈도우 자동 절전을 막는다. 화면은 꺼져도 된다."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def report():
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob("*.json"))]
    if not runs:
        sys.exit("아직 결과가 없습니다.")
    lines = ["평균 ± 표준편차 (시드별 500회 비행)", "", "| 방법 | 참조 행동 | 최고 속도 | 시드 | 도착 % | 충돌 % | 못 감 % | 도착 시간 (초) | 최소 거리 (m, 하위 5%) | 흔들림 (회) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    keys, bars = ("arrive", "crash", "stuck", "time", "nearest", "shakes"), {}
    for method in ("none", "bc", "ddpg", "td3"):
        for ref in (*REFS, "none"):
            if (method, ref) == ("none", "none"):
                continue
            group = [r["final"] for r in runs if (r["method"], r["reference"]) == (method, ref)]
            if method == "none":
                def act(env, obs):
                    env.reference = REFERENCES[ref]
                    return env.advice()
                group = [{str(t): evaluate(act, t, slow=SLOW) for t in TOPS}]
            for top in TOPS if group else ():
                x = np.array([[g[str(top)][k] for k in keys] for g in group], float)
                m, s = np.nanmean(x, 0), np.nanstd(x, 0, ddof=1) if len(x) > 1 else np.zeros(len(keys))
                bars[method, ref, top] = m[:2], s[:2]
                lines.append(f"| {method} | {ref} | {top:g} | {len(x) if method != 'none' else '-'} | "
                             + " | ".join(f"{a:.2f} ± {b:.2f}" if k == "nearest" else f"{a:.1f} ± {b:.1f}" for k, a, b in zip(keys, m, s)) + " |")
    lines += ["", "none은 학습 없이 참조 행동을 그대로 쓴 것이다."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey="row")
    methods, colors = [m for m in ("none", "bc", "ddpg", "td3") if any(k[0] == m for k in bars)], {"distance": "#f47230", "velocity": "#257de0", "potential": "#00a37a", "potential_static": "#c9a227", "none": "#8a8a8a"}
    refs = [r for r in colors if any(k[1] == r for k in bars)]
    width = 0.8 / len(refs)
    for col, top in enumerate(TOPS):
        for row, what in enumerate(("Arrived (%)", "Crashed (%)")):
            ax = axes[row, col]
            for j, ref in enumerate(refs):
                have = [i for i, m in enumerate(methods) if (m, ref, top) in bars]
                ax.bar([i + width * (j - (len(refs) - 1) / 2) for i in have], [bars[methods[i], ref, top][0][row] for i in have], width * 0.95, color=colors[ref],
                       yerr=[bars[methods[i], ref, top][1][row] for i in have], capsize=3, label=f"{ref} a*" if ref != "none" else "no a*")
            ax.set_xticks(range(len(methods)), [dict(none="no learning", bc="imitation").get(m, m.upper()) for m in methods])
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(f"Top speed {top:g} m/s")
            if col == 0:
                ax.set_ylabel(what)
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "report.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", nargs="*")
    ap.add_argument("--hours", type=float)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--slow", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    if a.job == ["export"]:
        for f in NETS.glob("*.pt"):
            np.savez(f.with_suffix(".npz"), **{k: v.numpy() for k, v in torch.load(f, weights_only=True).items()})
        return print("변환 완료:", NETS)
    if a.job == ["report"]:
        return report()
    if a.job:
        r = train(a.job[0], a.job[1], int(a.job[2]), a.steps)
        print(json.dumps(r, indent=1))
        return
    if not a.hours:
        sys.exit(__doc__)
    end = time.time() + a.hours * 3600
    jobs = [(m, r, s) for s in range(a.seeds) for m, r in
            ([(m, r) for m in ("td3", "ddpg") for r in (*REFS, "none")] if PROGRESS
             else [(m, r) for m in ("td3", "ddpg", "bc") for r in REFS])]
    jobs.sort(key=lambda j: not j[1].startswith("potential"))        # 제안 방법과 그 비교 기준부터
    jobs = [j for j in jobs if not (OUT / f"{j[0]}_{j[1]}_{j[2]}.json").exists()]
    print(f"할 일 {len(jobs)}개, 동시에 {a.workers}개", flush=True)
    stay_awake()
    longest, running = 0.0, {}
    with ThreadPoolExecutor(a.workers) as pool:
        while jobs or running:
            while jobs and len(running) < a.workers and time.time() + longest * 60 < end:
                j = jobs.pop(0)
                running[pool.submit(run_alone, j)] = j
            if not running:
                break
            job = next(as_completed(running))
            name = "_".join(map(str, running.pop(job)))
            try:
                r = job.result()
                longest = max(longest, r["minutes"])
                print(f"{time.strftime('%H:%M')} {name}: {r['minutes']:.0f}분   "
                      + "   ".join(f"{t} m/s 도착 {x['arrive']:.0f}% 충돌 {x['crash']:.0f}%" for t, x in r["final"].items()), flush=True)
            except Exception as e:
                print(f"{name} 실패: {e!r}", flush=True)
    print(f"남은 일 {len(jobs)}개. 다시 실행하면 이어서 합니다." if jobs else "모두 끝났습니다.")
    report()


if __name__ == "__main__":
    main()
