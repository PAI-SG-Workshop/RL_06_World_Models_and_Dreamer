# -*- coding: utf-8 -*-
"""M08. MuZero  ·  CartPole   (단일 파일: 다른 모듈을 import하지 않음)

계보     : -  →  MuZero
바뀐 것   : 학습한 모델(표현·동역학·예측) + MCTS
게임     : CartPole-v1 
실행     : python CartPole/M08_MuZero.py --seed 10          (결과: runs/MuZero_CartPole/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MuZero   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : representation s⁰ = h(o), dynamics (r^k, s^k) = g(s^{k−1}, a^k), prediction (p^k, v^k) = f(s^k);  replay of games
Parameters : simulations per move S, pUCT c, Dirichlet noise, unroll K, n-step n, γ, |B|, temperature schedule
for episode = 1, … until the step budget is used do
    for each step do
        MCTS from s⁰ = h(o): S simulations; select by pUCT  Q(s, a) + P(s, a) √N(s) / (1 + N(s, a)) · c (Q min-max normalized),
            expand the leaf with g and f, back up the discounted value
        Sample a from the root visit counts N(a)^{1/T}; store o, a, r, the visit distribution and the root value
        every U steps: sample positions; unroll K steps with the stored actions;
            L = Σ_k CE(π_t+k, p^k) + (z_t+k − v^k)² + (u_t+k − r^k)²  (z = n-step return bootstrapped with root values; values in h(x) scale)
    end for
end for
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "MuZero_CartPole"
ENV_ID = "CartPole-v1"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    hidden=64, gamma=0.997, total_steps=50000, latent=32,
    lr=0.001, simulations=25, pucb_c=1.25, dirichlet=0.25,
    noise_frac=0.25, unroll=5, n_step=10, batch_size=128,
    buffer_games=500, warmup=500, train_every=2, entropy_coef=0.01,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# 신경망 (의사코드 Input): 표현 h, 동역학 g, 예측 f
# ======================================================================
def h_tf(x):
    """MuZero 값 변환 h(x) = sign(x)(√(|x|+1) − 1) + εx (값·보상 목표를 이 척도로 학습)."""
    return torch.sign(x) * (torch.sqrt(torch.abs(x) + 1) - 1) + 0.001 * x


def h_inv(y):
    eps = 0.001
    return torch.sign(y) * (((torch.sqrt(1 + 4 * eps * (torch.abs(y) + 1 + eps)) - 1) / (2 * eps)) ** 2 - 1)


def scale01(x):
    """은닉 상태를 [0, 1]로 (원 논문과 같은 min-max)."""
    mn, mx = x.min(-1, keepdim=True).values, x.max(-1, keepdim=True).values
    return (x - mn) / (mx - mn + 1e-5)


class MuZeroNet(nn.Module):
    def __init__(self, space, n_act, hidden, latent):
        super().__init__()
        self.n_act = n_act
        self.enc = ObsEncoder(space)
        self.h = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ELU(), nn.Linear(hidden, latent))
        self.g = nn.Sequential(nn.Linear(latent + n_act, hidden), nn.ELU(), nn.Linear(hidden, latent + 1))
        self.f = nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, n_act + 1))

    def represent(self, o):
        return scale01(self.h(self.enc(o)))

    def dynamics(self, s, a):
        x = self.g(torch.cat([s, F.one_hot(a, self.n_act).float()], -1))
        return scale01(x[..., :-1]), x[..., -1]                  # 다음 은닉, 보상 (h 척도)

    def predict(self, s):
        x = self.f(s)
        return x[..., :-1], x[..., -1]                           # 정책 logits, 값 (h 척도)


class Node:
    __slots__ = ("prior", "state", "reward", "children", "N", "W")

    def __init__(self, prior):
        self.prior, self.state, self.reward, self.children, self.N, self.W = prior, None, 0.0, {}, 0, 0.0

    def value(self):
        return self.W / self.N if self.N else 0.0


class MinMax:
    def __init__(self):
        self.lo, self.hi = float("inf"), -float("inf")

    def update(self, v):
        self.lo, self.hi = min(self.lo, v), max(self.hi, v)

    def norm(self, v):
        return (v - self.lo) / (self.hi - self.lo) if self.hi > self.lo else v


@torch.no_grad()
def mcts(net, obs, cfg, rng, device, add_noise):
    """pUCT 탐색. 반환: (방문 분포, 루트 값)."""
    root = Node(1.0)
    root.state = net.represent(torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device).unsqueeze(0))
    logits, v = net.predict(root.state)
    pri = torch.softmax(logits, -1)[0].cpu().numpy()
    if add_noise:
        pri = (1 - cfg["noise_frac"]) * pri + cfg["noise_frac"] * rng.dirichlet([cfg["dirichlet"]] * len(pri))
    root.children = {a: Node(float(p)) for a, p in enumerate(pri)}
    mm = MinMax()
    for _ in range(cfg["simulations"]):
        node, path, acts = root, [root], []
        while node.children and node.state is not None:
            tot = np.sqrt(node.N)
            best, best_s = None, -1e9
            for a, ch in node.children.items():
                q = mm.norm(ch.reward + cfg["gamma"] * ch.value()) if ch.N else 0.0
                sc = q + cfg["pucb_c"] * ch.prior * tot / (1 + ch.N)
                if sc > best_s:
                    best, best_s = a, sc
            acts.append(best)
            node = node.children[best]
            path.append(node)
        parent = path[-2]
        s_next, r = net.dynamics(parent.state, torch.as_tensor([acts[-1]], device=device))
        node.state, node.reward = s_next, float(h_inv(r)[0])
        logits, v = net.predict(s_next)
        node.children = {a: Node(float(p)) for a, p in enumerate(torch.softmax(logits, -1)[0].cpu().numpy())}
        value = float(h_inv(v)[0])
        for nd in reversed(path):                                 # 할인 값 역전파
            nd.W += value
            nd.N += 1
            mm.update(nd.reward + cfg["gamma"] * nd.value())
            value = nd.reward + cfg["gamma"] * value
    visits = np.array([root.children[a].N for a in range(len(root.children))], dtype=np.float32)
    return visits / visits.sum(), root.value()


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(simulations=8, warmup=200)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_act = int(env.action_space.n)

    # [PC] Input  : representation s⁰ = h(o), dynamics (r^k, s^k) = g(s^{k−1}, a^k), prediction (p^k, v^k) = f(s^k);  replay of games
    net = MuZeroNet(env.observation_space, n_act, cfg["hidden"], cfg["latent"]).to(device)
    opt = optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    games = deque(maxlen=cfg["buffer_games"])
    # [PC] Parameters : simulations per move S, pUCT c, Dirichlet noise, unroll K, n-step n, γ, |B|, temperature schedule
    Kun, nst, gamma, B = cfg["unroll"], cfg["n_step"], cfg["gamma"], cfg["batch_size"]
    step, first, loss = 0, True, torch.zeros(())

    def sample_batch():
        obs, acts, tz, tr, tp, mask = [], [], [], [], [], []
        weights = np.array([len(g["a"]) for g in games], dtype=float)
        for gi in rng.choice(len(games), B, p=weights / weights.sum()):
            g = games[gi]
            L = len(g["a"])
            t = int(rng.integers(L))
            obs.append(g["o"][t])
            a_seq, z_seq, r_seq, p_seq, m_seq = [], [], [], [], []
            for k in range(Kun + 1):
                i = t + k
                # n-step 목표: 실제 보상 + 루트 값으로 bootstrap (episode 끝이 terminated면 0)
                if i < L:
                    end = min(i + nst, L)
                    z = sum(gamma ** (j - i) * g["r"][j] for j in range(i, end))
                    if end < L or not g["term"]:
                        z += gamma ** (end - i) * (g["v"][end] if end < L else g["v_last"])
                    z_seq.append(z)
                    p_seq.append(g["pi"][i])
                    m_seq.append(1.0)
                else:
                    z_seq.append(0.0)
                    p_seq.append(np.ones(n_act, np.float32) / n_act)
                    m_seq.append(0.0)
                if k > 0:
                    r_seq.append(g["r"][i - 1] if i - 1 < L else 0.0)
                if k < Kun:
                    a_seq.append(g["a"][i] if i < L else int(rng.integers(n_act)))
            acts.append(a_seq)
            tz.append(z_seq)
            tr.append(r_seq)
            tp.append(p_seq)
            mask.append(m_seq)
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        return T(obs), torch.as_tensor(np.asarray(acts), device=device).long(), T(tz), T(tr), T(tp), T(mask)

    # [PC] for episode = 1, … until the step budget is used do
    while step < total_steps:
        o = env.reset(seed=seed)[0] if first else env.reset()[0]
        first = False
        g = {"o": [], "a": [], "r": [], "pi": [], "v": [], "term": False, "v_last": 0.0}
        ep_ret = 0.0
        frac = step / total_steps
        temp = 1.0 if frac < 0.5 else (0.5 if frac < 0.75 else 0.25)
        # [PC] for each step do
        while True:
            # [PC] MCTS from s⁰ = h(o): S simulations; select by pUCT  Q(s, a) + P(s, a) √N(s) / (1 + N(s, a)) · c (Q min-max normalized),
            pi, root_v = mcts(net, o, cfg, rng, device, add_noise=True)
            # [PC] Sample a from the root visit counts N(a)^{1/T}; store o, a, r, the visit distribution and the root value
            p = pi ** (1 / temp)
            a = int(rng.choice(n_act, p=p / p.sum()))
            o2, r, terminated, truncated, _ = env.step(a)
            for kk, v in zip(("o", "a", "r", "pi", "v"), (np.asarray(o, dtype=np.float32), a, float(r), pi, root_v)):
                g[kk].append(v)
            step += 1
            ep_ret += float(r)
            o = o2
            if len(games) > 0 and step >= cfg["warmup"] and step % cfg["train_every"] == 0:
                # [PC] every U steps: sample positions; unroll K steps with the stored actions;
                O, Aa, Z, Rr, Pt, M = sample_batch()
                s = net.represent(O)
                logits, v = net.predict(s)
                # [PC] L = Σ_k CE(π_t+k, p^k) + (z_t+k − v^k)² + (u_t+k − r^k)²  (z = n-step return bootstrapped with root values; values in h(x) scale)
                loss = (-(Pt[:, 0] * F.log_softmax(logits, -1)).sum(-1) * M[:, 0]).mean() + ((h_tf(Z[:, 0]) - v) ** 2 * M[:, 0]).mean()
                for k in range(Kun):
                    s, r_pred = net.dynamics(s, Aa[:, k])
                    s.register_hook(lambda grad: grad * 0.5)                  # 은닉 상태 기울기 ½ (원 논문)
                    logits, v = net.predict(s)
                    lk = (-(Pt[:, k + 1] * F.log_softmax(logits, -1)).sum(-1) * M[:, k + 1]).mean() + \
                        ((h_tf(Z[:, k + 1]) - v) ** 2 * M[:, k + 1]).mean() + ((h_tf(Rr[:, k]) - r_pred) ** 2).mean()
                    loss = loss + lk / Kun
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            if terminated or truncated:
                break
        g["term"] = bool(terminated)
        if not terminated:
            g["v_last"] = mcts(net, o, cfg, rng, device, add_noise=False)[1]
        games.append(g)
        rec.episode(step, ep_ret, len(g["a"]), is_success(terminated, r))
        if len(rec.returns) % 10 == 0:
            print(f"[muzero] step={step} return={ep_ret:.1f} temp={temp} loss={float(loss.detach()):.4f}", flush=True)
    env.close()
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

