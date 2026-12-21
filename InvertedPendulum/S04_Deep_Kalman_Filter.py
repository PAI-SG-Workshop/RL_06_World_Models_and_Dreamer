# -*- coding: utf-8 -*-
"""S04. Deep Kalman Filter  ·  InvertedPendulum   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Gaussian RSSM  →  Deep Kalman Filter
바뀐 것   : 비선형 Gaussian 상태공간 + 변분 추론 (역방향 GRU)
게임     : InvertedPendulum-v5 
실행     : python InvertedPendulum/S04_Deep_Kalman_Filter.py --seed 10          (예산 --steps = gradient step 수, 결과: runs/Deep_Kalman_Filter_InvertedPendulum/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 보상을 쓰지 않는 동역학 학습. 자료 = 잡음 섞인 규칙 정책의 episode, 마지막 10% episode는 시험 자료.
           판정(학습 확인) = 시험 구간의 H step 개루프 예측 오차(정규화 MSE)가 학습 전의 절반 이하이고
           '변화 없음'(마지막 관측 유지) 기준선보다 낮음.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Deep Kalman Filter   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : transition p(z_t | z_{t−1}, a_{t−1}) (gated), emission p(s_t | z_t),   ◀
    inference q(z_t | z_{t−1}, s_{t:T}) by a backward GRU + combiner
Parameters : gradient steps K, batch size, learning rate, context C, horizon H
D ← episodes of a noisy rule policy (InvertedPendulum) or random actions (HalfCheetah); last 10% for test
Normalize states by the training mean and std, actions by the action bound
for k = 1, K do
    Sample a minibatch of trajectory segments
    L = −ELBO / T = (1/T) Σ_t [−E_q log p(s_t | z_t) + KL(q(z_t | z_{t−1}, s_{t:T}) ‖ p(z_t | z_{t−1}, a_{t−1}))]   ◀
    Gradient step on L (Adam, gradient norm clipped)
    every N steps: open-loop error on test segments: from the first C states: infer z (mean), then roll the transition mean H steps with the actions
end for
Report the error before training, after training and of the no-change baseline (last state held)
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


NAME = "Deep_Kalman_Filter_InvertedPendulum"
ENV_ID = "InvertedPendulum-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=20000, data_steps=50000, hidden=128, lr=0.001,
    batch_size=64, context=8, horizon=16, stride=4,
    unroll=8, eval_every=1000, test_segments=256, latent=8,
    policy_noise=1.0,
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


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def finish(out_dir, summary):
    """의사코드 밖: 에피소드 판정이 없는 실행의 결과 저장."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done] " + ", ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, (list, dict))), flush=True)
    print("RL_RUN_END status=ok", flush=True)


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
# 자료 (의사코드 collect): episode 단위로 모아 마지막 10% episode를 시험 자료로
# ======================================================================
def collect(env, n_steps, seed):
    """InvertedPendulum: 잡음 섞인 규칙 정책 u = clip(K·s + N(0, σ²)) (규칙만 쓰면 너무 단조롭고 무작위만 쓰면 곧 쓰러짐).
    HalfCheetah: 균일 무작위 행동. episode 목록 [(S (T+1, n), A (T, m))]을 돌려준다."""
    rng = np.random.default_rng(seed)
    lo, hi = env.action_space.low, env.action_space.high
    eps, got, first = [], 0, True
    while got < n_steps:
        s, _ = env.reset(seed=seed if first else None)
        first = False
        S, A = [s], []
        while True:
            a = np.clip(np.array([0.5, 8.0, 0.5, 1.0]) @ s + rng.normal(0.0, CFG["policy_noise"]), lo, hi)
            a = np.asarray(a, dtype=np.float32).reshape(lo.shape)
            s, _, terminated, truncated, _ = env.step(a)
            S.append(s)
            A.append(a)
            got += 1
            if terminated or truncated or got >= n_steps:
                break
        eps.append((np.asarray(S, np.float32), np.asarray(A, np.float32)))
    return eps


def segments(eps, length, stride):
    """길이 length의 (상태 length개, 행동 length − 1개) 구간."""
    Ss, As = [], []
    for S, A in eps:
        for i in range(0, len(S) - length + 1, stride):
            Ss.append(S[i:i + length])
            As.append(A[i:i + length - 1])
    return np.asarray(Ss, np.float32), np.asarray(As, np.float32)


def mlp(i, o, h, act=nn.ELU):
    return nn.Sequential(nn.Linear(i, h), act(), nn.Linear(h, h), act(), nn.Linear(h, o))


# ======================================================================
# 모형 (의사코드 Input)
# ======================================================================
class Model(nn.Module):
    """Deep Kalman Filter: p(z_t | z_{t−1}, a_{t−1}) = N(μ_tr, σ_tr) (게이트 전이), p(s_t | z_t) = N(μ_em(z_t), σ_s),
    추론 q(z_t | z_{t−1}, s_{t:T}) = 역방향 GRU + combiner (Krishnan 2017의 ST-L)."""

    def __init__(self, n, m, cfg):
        super().__init__()
        h, d = cfg["hidden"], cfg["latent"]
        self.d = d
        self.gate = mlp(d + m, d, h)
        self.prop = mlp(d + m, d, h)
        self.lin = nn.Linear(d + m, d)
        self.tr_std = mlp(d + m, d, h)
        self.em = mlp(d, n, h)
        self.log_sig_s = nn.Parameter(torch.zeros(n) - 1.0)
        self.rnn = nn.GRU(n, h, batch_first=True)
        self.comb = nn.Linear(d, h)
        self.q_out = nn.Linear(h, 2 * d)
        self.z0 = nn.Parameter(torch.zeros(d))

    def transition(self, z, a):
        x = torch.cat([z, a], -1)
        g = torch.sigmoid(self.gate(x))
        mu = (1 - g) * self.lin(x) + g * self.prop(x)
        return mu, F.softplus(self.tr_std(x)) + 1e-3

    def infer(self, S, A, sample=True):
        """역방향 GRU로 s_{t:T}를 요약, combiner h = ½(tanh(W z_{t−1}) + h_back). z_t ~ q. KL 합도 함께."""
        Bn, T, _ = S.shape
        hb = self.rnn(torch.flip(S, [1]))[0].flip(1)
        z = self.z0.expand(Bn, -1)
        kl, zs = 0.0, []
        for t in range(T):
            hc = 0.5 * (torch.tanh(self.comb(z)) + hb[:, t])
            mu_q, ls_q = self.q_out(hc).chunk(2, -1)
            sd_q = F.softplus(ls_q) + 1e-3
            if t == 0:
                mu_p, sd_p = torch.zeros_like(mu_q), torch.ones_like(sd_q)
            else:
                mu_p, sd_p = self.transition(z, A[:, t - 1])
            kl = kl + (torch.log(sd_p / sd_q) + (sd_q ** 2 + (mu_q - mu_p) ** 2) / (2 * sd_p ** 2) - 0.5).sum(-1).mean()
            z = mu_q + sd_q * torch.randn_like(sd_q) if sample else mu_q
            zs.append(z)
        return torch.stack(zs, 1), kl

    def loss(self, S, A):
        """음의 ELBO / T = −E_q[log p(s_t | z_t)] + KL(q ‖ p)."""
        Z, kl = self.infer(S, A)
        sig = self.log_sig_s.exp()
        nll = (0.5 * ((S - self.em(Z)) / sig) ** 2 + self.log_sig_s).sum(-1).mean()
        return (nll * S.shape[1] + kl) / S.shape[1]

    def predict(self, Sc, A, H):
        """앞 C step으로 z_{C−1} 추론(평균) → 전이 평균으로 H step → 방출 평균."""
        Z, _ = self.infer(Sc, A, sample=False)
        z, C, out = Z[:, -1], Sc.shape[1], []
        for h in range(H):
            z, _ = self.transition(z, A[:, C - 1 + h])
            out.append(self.em(z))
        return torch.stack(out, 1)


@torch.no_grad()
def open_loop_error(model, S, A, C, H):
    """시험 구간: 앞 C 상태를 보고 다음 H 상태를 행동만으로 예측 (정규화 좌표 MSE, H step 평균)."""
    model.eval()
    pred = model.predict(S[:, :C], A, H)
    model.train()
    return float(((pred - S[:, C:C + H]) ** 2).mean())


# ======================================================================
# train(): 의사코드 순서 (--steps = gradient step 수)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    if total_steps <= 2600:                                       # 스모크 축소 (자료 양만 줄임)
        cfg["data_steps"] = 5000
    env = make_env()
    env.action_space.seed(seed)
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    # [PC] Input  : transition p(z_t | z_{t−1}, a_{t−1}) (gated), emission p(s_t | z_t),
    model = Model(n, m, cfg).to(device)
    # [PC] Parameters : gradient steps K, batch size, learning rate, context C, horizon H
    C, H, L = cfg["context"], cfg["horizon"], cfg["context"] + cfg["horizon"]
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    # [PC] D ← episodes of a noisy rule policy (InvertedPendulum) or random actions (HalfCheetah); last 10% for test
    eps = collect(env, cfg["data_steps"], seed)
    env.close()
    n_test = max(1, len(eps) // 10)
    tr_eps, te_eps = eps[:-n_test], eps[-n_test:]
    # [PC] Normalize states by the training mean and std, actions by the action bound
    allS = np.concatenate([S for S, _ in tr_eps])
    mu, sd = allS.mean(0), allS.std(0) + 1e-6
    a_scale = env.action_space.high.astype(np.float32)
    norm = lambda SA: (to_t((SA[0] - mu) / sd, device), to_t(SA[1] / a_scale, device))
    Str, Atr = norm(segments(tr_eps, L, cfg["stride"]))
    Ste, Ate = norm(segments(te_eps, L, L))
    if len(Ste) == 0:                                             # 시험 episode가 짧으면 학습 episode 끝부분을 쓴다
        Ste, Ate = norm(segments(eps[-3:], L, L))
    Ste, Ate = Ste[:cfg["test_segments"]], Ate[:cfg["test_segments"]]
    baseline = float(((Ste[:, C:C + H] - Ste[:, C - 1:C]) ** 2).mean())        # 마지막 관측을 그대로 (변화 없음)
    initial = open_loop_error(model, Ste, Ate, C, H)
    print(f"[data] train segments={len(Str)} test segments={len(Ste)} baseline(no change)={baseline:.4f} initial={initial:.4f}", flush=True)
    log = [(0, None, initial)]
    rng = np.random.default_rng(seed)
    # [PC] for k = 1, K do
    for k in range(1, total_steps + 1):
        # [PC] Sample a minibatch of trajectory segments
        idx = torch.as_tensor(rng.integers(0, len(Str), cfg["batch_size"]), device=device)
        # [PC] L = −ELBO / T = (1/T) Σ_t [−E_q log p(s_t | z_t) + KL(q(z_t | z_{t−1}, s_{t:T}) ‖ p(z_t | z_{t−1}, a_{t−1}))]
        loss = model.loss(Str[idx], Atr[idx])
        # [PC] Gradient step on L (Adam, gradient norm clipped)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        # [PC] every N steps: open-loop error on test segments: from the first C states: infer z (mean), then roll the transition mean H steps with the actions
        if k % cfg["eval_every"] == 0 or k == total_steps:
            err = open_loop_error(model, Ste, Ate, C, H)
            log.append((k, float(loss), err))
            print(f"[{name}] step={k} loss={float(loss):.4f} open_loop_mse={err:.4f} (baseline {baseline:.4f}) {time.time() - t0:.0f}s", flush=True)
    # [PC] Report the error before training, after training and of the no-change baseline (last state held)
    final = log[-1][2]
    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["grad_step", "train_loss", "open_loop_mse"])
        w.writerows(log)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    finish(out_dir, dict(name=name, seed=seed, grad_steps=total_steps, data_steps=cfg["data_steps"], context=C, horizon=H,
                         initial_loss=round(initial, 6), final_loss=round(final, 6), baseline_loss=round(baseline, 6),
                         wall_sec=round(time.time() - t0, 1)))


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

