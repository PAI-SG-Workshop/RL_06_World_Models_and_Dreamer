# -*- coding: utf-8 -*-
"""W07. PlaNet (RSSM + CEM)  ·  HalfCheetah   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Gaussian RSSM  →  PlaNet (RSSM + CEM)
바뀐 것   : 무작위 후보 대신 CEM 계획
게임     : HalfCheetah-v5 
실행     : python HalfCheetah/W07_PlaNet.py --seed 10          (예산 --steps = 환경 step 수 (prefill 포함), 결과: runs/PlaNet_HalfCheetah/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — PlaNet (RSSM + CEM)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : RSSM  h_t = GRU(h_{t−1}, z_{t−1}, a_{t−1}),  prior p(z_t | h_t),  posterior q(z_t | h_t, e(s_t))  (Gaussian z);
    heads on (h, z): ŝ, r̂, ĉ
Parameters : planning horizon H, candidates N, prefill steps S, batch B × sequence length L, free nats, γ
Collect D (episodes) with S random steps; normalize observations with the mean and std of the prefill
Pretrain the model on sequences of D
while the step budget remains do   (one planning episode per iteration)
    Reset the environment, observe s; (h, z) ← 0
    for each step of the episode (until terminated or truncated) do
        Filter: h ← GRU(h, z, a_prev),  z ~ q(z | h, e(s))
        CEM: for i = 1, I: sample N sequences from the current distribution (categorical per step,   ◀
            or Gaussian per step for continuous actions), score them through the prior as before, refit to the top K
        Take the first action of the final distribution (most likely class / mean)   ◀
        Execute it; observe r, s', d; store in the current episode of D;  s ← s', a_prev ← a
    end for
    Train on B sequences of length L from D (u per collected step):
        L = Σ_t [‖ŝ_t − s_t‖² + (r̂_t − r_t)² + BCE(ĉ_t, d_t) + max(KL(q ‖ p), free nats)]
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


NAME = "PlaNet_HalfCheetah"
ENV_ID = "HalfCheetah-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=100000, prefill=5000, pretrain=300, buffer_episodes=200,
    hidden=128, latent_dim=32, gru_dim=128, stoch_dim=32,
    embed_dim=128, min_std=0.1, free_nats=3.0, lr=0.0003,
    gamma=0.99, cem_iters=4, elite=64, seq_len=32,
    buffer_size=50000, horizon=15, candidates=512, batch_size=16,
    train_per_episode=20,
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
    """Pendulum·HalfCheetah: 종료 상태가 없어 성공 개념 없음 (판정은 반환 기준값으로만)."""
    return False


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


def reset_env(env, seed=None):
    return (env.reset(seed=seed) if seed is not None else env.reset())[0]


# ======================================================================
# 세계 모델 (의사코드 Input)
# ======================================================================
class GaussianRSSM(nn.Module):
    """legacy d_03/d_04: h_t = GRU(h, [z, a]), prior p(z | h), posterior q(z | h, e(s)), Gaussian z."""

    def __init__(self, obs_dim, act_in, cfg):
        super().__init__()
        H, G, Z, E = cfg["hidden"], cfg["gru_dim"], cfg["stoch_dim"], cfg["embed_dim"]
        self.G, self.Z, self.min_std = G, Z, cfg["min_std"]
        self.enc = nn.Sequential(nn.Linear(obs_dim, H), nn.ELU(), nn.Linear(H, E))
        self.pre = nn.Sequential(nn.Linear(Z + act_in, H), nn.ELU())
        self.gru = nn.GRUCell(H, G)
        self.prior = nn.Sequential(nn.Linear(G, H), nn.ELU(), nn.Linear(H, 2 * Z))
        self.post = nn.Sequential(nn.Linear(G + E, H), nn.ELU(), nn.Linear(H, 2 * Z))
        L = G + Z
        self.obs_head = nn.Sequential(nn.Linear(L, H), nn.ELU(), nn.Linear(H, obs_dim))
        self.rew_head = nn.Sequential(nn.Linear(L, H), nn.ELU(), nn.Linear(H, 1))
        self.done_head = nn.Sequential(nn.Linear(L, H), nn.ELU(), nn.Linear(H, 1))

    def init(self, B, device):
        return torch.zeros(B, self.G, device=device), torch.zeros(B, self.Z, device=device)

    def _sample(self, stats):
        m, r = stats.chunk(2, -1)
        sd = F.softplus(r) + self.min_std
        return m + sd * torch.randn_like(m), m, sd

    def observe(self, h, z, a, e):
        h = self.gru(self.pre(torch.cat([z, a], -1)), h)
        _, pm, ps = self._sample(self.prior(h))
        z, qm, qs = self._sample(self.post(torch.cat([h, e], -1)))
        return h, z, (pm, ps), (qm, qs)

    def imagine(self, h, z, a):
        h = self.gru(self.pre(torch.cat([z, a], -1)), h)
        z, _, _ = self._sample(self.prior(h))
        return h, z

    @staticmethod
    def kl(p, q):
        pm, ps = p
        qm, qs = q
        return (torch.log(ps / qs) + (qs ** 2 + (qm - pm) ** 2) / (2 * ps ** 2) - 0.5).sum(-1)


class EpisodeBuffer:
    """episode 단위 저장, 길이 L 구간 표본 (짧으면 mask로 채움)."""

    def __init__(self, max_episodes):
        self.episodes, self.cur = deque(maxlen=max_episodes), []

    def add(self, s, a, r, term, end):
        self.cur.append((s, a, r, float(term)))
        if end:
            self.episodes.append(self.cur)
            self.cur = []

    def sample(self, B, L, rng):
        cols = [[], [], [], [], []]
        for _ in range(B):
            ep = self.episodes[rng.integers(len(self.episodes))]
            st = rng.integers(0, max(1, len(ep) - 1))
            w = ep[st:st + L]
            pad = L - len(w)
            cols[0].append([x[0] for x in w] + [np.zeros_like(w[0][0])] * pad)
            cols[1].append([x[1] for x in w] + [np.zeros_like(w[0][1])] * pad)
            cols[2].append([x[2] for x in w] + [0.0] * pad)
            cols[3].append([x[3] for x in w] + [0.0] * pad)
            cols[4].append([1.0] * len(w) + [0.0] * pad)
        return [np.asarray(c, dtype=np.float32) for c in cols]


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(prefill=300, pretrain=20, candidates=32, horizon=5, train_per_episode=2, cem_iters=2, elite=8)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    act_in = act_dim
    low, high = env.action_space.low, env.action_space.high
    enc_a = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC] Input  : RSSM  h_t = GRU(h_{t−1}, z_{t−1}, a_{t−1}),  prior p(z_t | h_t),  posterior q(z_t | h_t, e(s_t))  (Gaussian z);
    model = GaussianRSSM(obs_dim, act_in, cfg).to(device)
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    # [PC] Parameters : planning horizon H, candidates N, prefill steps S, batch B × sequence length L, free nats, γ
    H, N, gamma = cfg["horizon"], cfg["candidates"], cfg["gamma"]
    D = EpisodeBuffer(cfg["buffer_episodes"])
    # [PC] Collect D (episodes) with S random steps; normalize observations with the mean and std of the prefill
    S0, s = [], reset_env(env, seed)
    for _ in range(cfg["prefill"]):
        a = env.action_space.sample()
        s2, r, terminated, truncated, _ = env.step(a)
        D.add(s, np.asarray(enc_a(a).cpu()), float(r), terminated, terminated or truncated)
        S0.append(s)
        s = reset_env(env) if (terminated or truncated) else s2
    if D.cur:                                      # 끝나지 않은 prefill episode도 저장 (다음 episode는 reset부터)
        D.episodes.append(D.cur)
        D.cur = []
    mu, sd = np.mean(S0, 0).astype(np.float32), (np.std(S0, 0) + 1e-6).astype(np.float32)
    mu_t, sd_t = T(mu), T(sd)
    norm = lambda x: (x - mu_t) / sd_t
    step = cfg["prefill"]                         # 예산은 prefill 포함

    def train_batch():
        o, a, r, d, m = (T(x) for x in D.sample(cfg["batch_size"], cfg["seq_len"], rng))
        o = norm(o)
        B, L = o.shape[:2]
        e = model.enc(o)
        h, z = model.init(B, device)
        lat, kl = [], []
        prev_a = torch.zeros_like(a[:, 0])
        for t in range(L):
            h, z, p, q = model.observe(h, z, prev_a, e[:, t])
            lat.append(torch.cat([h, z], -1))
            kl.append(torch.clamp(model.kl(p, q), min=cfg["free_nats"]))
            prev_a = a[:, t]
        lat, valid = torch.stack(lat, 1), m > 0.5
        lv = lat[valid]
        loss = F.mse_loss(model.obs_head(lv), o[valid]) + F.mse_loss(model.rew_head(lv).squeeze(-1), r[valid]) + \
            F.binary_cross_entropy_with_logits(model.done_head(lv).squeeze(-1), d[valid]) + torch.stack(kl, 1)[valid].mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        return loss.item()

    # [PC] Pretrain the model on sequences of D
    for _ in range(cfg["pretrain"]):
        loss = train_batch()
    # [PC] while the step budget remains do   (one planning episode per iteration)
    while step < total_steps:
        # [PC] Reset the environment, observe s; (h, z) ← 0
        s = reset_env(env)
        ep_ret, ep_len = 0.0, 0
        with torch.no_grad():
            h, z = model.init(1, device)
        a_prev = torch.zeros(1, act_in, device=device)
        # [PC] for each step of the episode (until terminated or truncated) do
        while True:
            with torch.no_grad():
                # [PC] Filter: h ← GRU(h, z, a_prev),  z ~ q(z | h, e(s))
                h, z, _, _ = model.observe(h, z, a_prev, model.enc(norm(T(s)).unsqueeze(0)))

                def rollout(acts):
                    """acts: (n, H, act_in) → 점수 (n,)."""
                    n = acts.shape[0]
                    hh, zz = h.repeat(n, 1), z.repeat(n, 1)
                    sc, al = torch.zeros(n, device=device), torch.ones(n, device=device)
                    for k in range(H):
                        hh, zz = model.imagine(hh, zz, acts[:, k])
                        lt = torch.cat([hh, zz], -1)
                        sc += (gamma ** k) * al * model.rew_head(lt).squeeze(-1)
                        al = al * (1.0 - torch.sigmoid(model.done_head(lt).squeeze(-1)))
                    return sc
                # [PC] CEM: for i = 1, I: sample N sequences from the current distribution (categorical per step,
                lo_t, hi_t = T(low), T(high)
                mean, std = torch.zeros(H, act_dim, device=device), torch.ones(H, act_dim, device=device) * (hi_t - lo_t) / 2
                for _ in range(cfg["cem_iters"]):
                    acts = torch.max(torch.min(mean + std * torch.randn(N, H, act_dim, device=device), hi_t), lo_t)
                    sc = rollout(acts)
                    elite = acts[sc.topk(cfg["elite"]).indices]
                    mean, std = elite.mean(0), elite.std(0) + 1e-3
                # [PC] Take the first action of the final distribution (most likely class / mean)
                a = mean[0].cpu().numpy()
            a = int(a) if np.ndim(a) == 0 else np.asarray(a, dtype=np.float32)
            # [PC] Execute it; observe r, s', d; store in the current episode of D;  s ← s', a_prev ← a
            s2, r, terminated, truncated, _ = env.step(a)
            a_prev = enc_a([a]) if np.ndim(a) == 0 else enc_a(a).unsqueeze(0)
            D.add(s, a_prev[0].cpu().numpy(), float(r), terminated, terminated or truncated)
            step += 1
            ep_ret += float(r)
            ep_len += 1
            s = s2
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, ep_len, is_success(terminated, r))
        # [PC] Train on B sequences of length L from D (u per collected step):
        for _ in range(cfg["train_per_episode"]):
            loss = train_batch()
        print(f"[iter] step={step} return={ep_ret:.1f} len={ep_len} model_loss={loss:.4f}", flush=True)
    env.close()
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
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

