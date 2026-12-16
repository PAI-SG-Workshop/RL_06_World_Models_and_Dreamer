# -*- coding: utf-8 -*-
"""W05. Latent World Model  ·  HalfCheetah   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Model-based RL (random-shooting MPC) + AE  →  Latent World Model
바뀐 것   : 결정적 잠재 동역학 + decoder·보상·종료 머리로 계획
게임     : HalfCheetah-v5 
실행     : python HalfCheetah/W05_Latent_World_Model.py --seed 10          (예산 --steps = 환경 step 수 (prefill 포함), 결과: runs/Latent_World_Model_HalfCheetah/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Latent World Model   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : encoder z = e(s), latent dynamics z' = f(z, a), heads ŝ' = d(z'), r̂ = r(z'), ĉ = c(z')  (deterministic latent)   ◀
Parameters : planning horizon H, candidates N, prefill steps S, gradient steps per collected step u, γ
Collect D with S random steps; normalize observations with the mean and std of the prefill
Pretrain the model on D
while the step budget remains do   (one planning episode per iteration)
    Reset the environment and observe s
    for each step of the episode (until terminated or truncated) do
        z ← e(s); sample N action sequences (a_1 … a_H) uniformly at random
        Roll each through f: z ← f(z, a_k), score = Σ_k γ^k alive_k r(z),  alive_{k+1} = alive_k (1 − σ(c(z)))   ◀
        Execute the first action of the best sequence; observe r, s', d; store (s, a, r, s', d) in D;  s ← s'
    end for
    Train on minibatches of D (u per collected step):  L = ‖f(e(s), a) − sg(e(s'))‖² + ‖d(f(e(s), a)) − s'‖² + (r̂ − r)² + BCE(ĉ, d)   ◀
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


NAME = "Latent_World_Model_HalfCheetah"
ENV_ID = "HalfCheetah-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=100000, prefill=5000, pretrain=300, buffer_episodes=200,
    hidden=128, latent_dim=32, gru_dim=128, stoch_dim=32,
    embed_dim=128, min_std=0.1, free_nats=3.0, lr=0.0003,
    gamma=0.99, cem_iters=4, elite=64, seq_len=32,
    buffer_size=50000, horizon=12, candidates=256, batch_size=128,
    train_per_episode=50,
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
class LatentWorldModel(nn.Module):
    """legacy d_02: s → z (encoder), (z, a) → z' (결정적 동역학), z' → ŝ', r̂, 종료 logit."""

    def __init__(self, obs_dim, act_in, latent, hidden):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ELU(), nn.Linear(hidden, latent))
        self.dynamics = nn.Sequential(nn.Linear(latent + act_in, hidden), nn.ELU(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, obs_dim))
        self.reward = nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, 1))
        self.done = nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, 1))

    def next_latent(self, z, a):
        return self.dynamics(torch.cat([z, a], dim=-1))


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

    # [PC] Input  : encoder z = e(s), latent dynamics z' = f(z, a), heads ŝ' = d(z'), r̂ = r(z'), ĉ = c(z')  (deterministic latent)
    model = LatentWorldModel(obs_dim, act_in, cfg["latent_dim"], cfg["hidden"]).to(device)
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    # [PC] Parameters : planning horizon H, candidates N, prefill steps S, gradient steps per collected step u, γ
    H, N, gamma = cfg["horizon"], cfg["candidates"], cfg["gamma"]
    D = deque(maxlen=cfg["buffer_size"])          # (s, a, r, s', terminated)
    # [PC] Collect D with S random steps; normalize observations with the mean and std of the prefill
    S0, s = [], reset_env(env, seed)
    for _ in range(cfg["prefill"]):
        a = env.action_space.sample()
        s2, r, terminated, truncated, _ = env.step(a)
        D.append((s, a, float(r), s2, float(terminated)))
        S0.append(s)
        s = reset_env(env) if (terminated or truncated) else s2
    mu, sd = np.mean(S0, 0).astype(np.float32), (np.std(S0, 0) + 1e-6).astype(np.float32)
    mu_t, sd_t = T(mu), T(sd)
    norm = lambda x: (x - mu_t) / sd_t
    step = cfg["prefill"]                         # 예산은 prefill 포함

    def train_batch():
        idx = rng.integers(0, len(D), cfg["batch_size"])
        s_, a_, r_, s2_, d_ = zip(*[D[i] for i in idx])
        sb, s2b, ab, rb, db = norm(T(s_)), norm(T(s2_)), enc_a(a_), T(r_), T(d_)
        z = model.encoder(sb)
        with torch.no_grad():
            z_target = model.encoder(s2b)
        zp = model.next_latent(z, ab)
        loss = F.mse_loss(zp, z_target) + F.mse_loss(model.decoder(zp), s2b) + \
            F.mse_loss(model.reward(zp).squeeze(-1), rb) + F.binary_cross_entropy_with_logits(model.done(zp).squeeze(-1), db)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        return loss.item()

    # [PC] Pretrain the model on D
    for _ in range(cfg["pretrain"]):
        loss = train_batch()
    # [PC] while the step budget remains do   (one planning episode per iteration)
    while step < total_steps:
        # [PC] Reset the environment and observe s
        s = reset_env(env)
        ep_ret, ep_len = 0.0, 0
        # [PC] for each step of the episode (until terminated or truncated) do
        while True:
            with torch.no_grad():
                # [PC] z ← e(s); sample N action sequences (a_1 … a_H) uniformly at random
                z0 = model.encoder(norm(T(s)).unsqueeze(0)).repeat(N, 1)
                seqs = rng.uniform(low, high, size=(N, H, act_dim)).astype(np.float32)
                # [PC] Roll each through f: z ← f(z, a_k), score = Σ_k γ^k alive_k r(z),  alive_{k+1} = alive_k (1 − σ(c(z)))
                zz, score, alive = z0, torch.zeros(N, device=device), torch.ones(N, device=device)
                for k in range(H):
                    zz = model.next_latent(zz, enc_a(seqs[:, k]))
                    score += (gamma ** k) * alive * model.reward(zz).squeeze(-1)
                    alive = alive * (1.0 - torch.sigmoid(model.done(zz).squeeze(-1)))
                a = seqs[int(score.argmax())][0]
            a = int(a) if np.ndim(a) == 0 else np.asarray(a, dtype=np.float32)
            # [PC] Execute the first action of the best sequence; observe r, s', d; store (s, a, r, s', d) in D;  s ← s'
            s2, r, terminated, truncated, _ = env.step(a)
            D.append((s, a, float(r), s2, float(terminated)))
            step += 1
            ep_ret += float(r)
            ep_len += 1
            s = s2
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, ep_len, is_success(terminated, r))
        # [PC] Train on minibatches of D (u per collected step):  L = ‖f(e(s), a) − sg(e(s'))‖² + ‖d(f(e(s), a)) − s'‖² + (r̂ − r)² + BCE(ĉ, d)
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

