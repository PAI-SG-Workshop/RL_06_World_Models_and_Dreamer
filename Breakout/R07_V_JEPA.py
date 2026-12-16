# -*- coding: utf-8 -*-
"""R07. V-JEPA  ·  Breakout   (단일 파일: 다른 모듈을 import하지 않음)

계보     : I-JEPA  →  V-JEPA
바뀐 것   : 3D conv 영상 encoder + tube mask
게임     : ALE/Breakout-v5 
실행     : python Breakout/R07_V_JEPA.py --seed 10          (예산 --steps = gradient step 수, 결과: runs/V_JEPA_Breakout/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
환경     : ALE Breakout, legacy와 같은 전처리 (frame skip 4, 84 × 84 RGB, 목숨을 잃어도 계속, reset 뒤 FIRE)
규칙     : 보상을 쓰지 않는 표현 학습. 무작위 행동으로 모은 자료의 마지막 10%를 시험 자료로 둔다.
           판정(학습 확인) = 시험 손실이 학습 전의 절반 이하, AE는 평균 이미지 기준선보다 낮음, JEPA는 잠재 퍼짐 latent_std >= 0.05.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — V-JEPA   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : 3D-conv video encoder e over 8-frame clips, predictor g, EMA target encoder ē
Parameters : gradient steps K, minibatch size B, learning rate α, EMA momentum τ = 0.996
Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test
Measure the loss on D_test before training (initial loss)
for k = 1, K do
    Sample a minibatch from D_train
    c̃ = clip with a random 4-frame × 28 × 28 tube masked;  ẑ = LN(g(e(c̃))),  z = LN(ē(c))   ◀
    L = smooth-L1(ẑ, sg(z))   ◀
    θ ← θ − α ∇_θ L; ē ← τ ē + (1 − τ) e
    every K/10 steps: loss on D_test
end for
Report the final D_test loss and the spread of the target latents (collapse check)
"""

import argparse
import copy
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


NAME = "V_JEPA_Breakout"
ENV_ID = "ALE/Breakout-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=24000, frames=16000, batch_size=64, lr=0.0003,
    latent=128, ema=0.996, max_episode_steps=100000, clip=8,
    span=8,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    """Breakout: legacy J_*/d_0*_breakout과 같은 전처리 (frame skip 4, 84x84 RGB, 목숨을 잃어도 계속)."""
    import ale_py
    gym.register_envs(ale_py)
    env = gym.make(ENV_ID, frameskip=1, full_action_space=False)
    env = gym.wrappers.AtariPreprocessing(env, noop_max=10, frame_skip=4, screen_size=84, terminal_on_life_loss=False,
                                          grayscale_obs=False, scale_obs=False)
    return gym.wrappers.TimeLimit(env, max_episode_steps=CFG["max_episode_steps"])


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
    """Breakout: 성공 개념 없음 (반환만 본다)."""
    return False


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


def reset_env(env, seed=None):
    """Breakout은 reset 뒤 FIRE를 눌러야 공이 나온다 (legacy maybe_fire와 같음)."""
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    obs, _, terminated, truncated, _ = env.step(1)
    if terminated or truncated:
        obs, _ = env.reset()
    return obs


def chw(x, device):
    """HWC uint8 [0, 255] (… × 84 × 84 × 3) → CHW float [0, 1]."""
    t = torch.as_tensor(np.asarray(x), device=device).float() / 255.0
    return t.movedim(-1, -3)


class ConvEncoder(nn.Module):
    """legacy SmallEncoder: 84 × 84 × 3 → 벡터."""

    def __init__(self, out_dim):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.ELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ELU(),
                                  nn.Conv2d(64, 64, 4, 2, 1), nn.ELU(), nn.Flatten())
        self.fc = nn.Linear(64 * 10 * 10, out_dim)

    def forward(self, x):
        lead = x.shape[:-3]
        return self.fc(self.conv(x.reshape(-1, *x.shape[-3:]))).reshape(*lead, -1)


class ConvDecoder(nn.Module):
    """legacy SmallDecoder: 벡터 → 84 × 84 × 3 (sigmoid)."""

    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, 64 * 10 * 10), nn.ELU())
        self.deconv = nn.Sequential(nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ELU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ELU(),
                                    nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ELU())
        self.out = nn.Conv2d(16, 3, 3, 1, 1)

    def forward(self, z):
        lead = z.shape[:-1]
        x = self.deconv(self.fc(z.reshape(-1, z.shape[-1])).view(-1, 64, 10, 10))
        x = F.interpolate(x, size=(84, 84), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.out(x)).reshape(*lead, 3, 84, 84)


# ======================================================================
# 신경망 (의사코드 Input)
# ======================================================================
def make_encoder(obs_dim, latent):
    return ConvEncoder(latent)


def make_decoder(obs_dim, latent):
    return ConvDecoder(latent)


class VideoEncoder(nn.Module):
    """legacy J_07: 3D conv, (B, T, 3, 84, 84) → 벡터."""

    def __init__(self, latent):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(3, 32, (3, 4, 4), (1, 2, 2), (1, 1, 1)), nn.ELU(),
                                 nn.Conv3d(32, 64, (3, 4, 4), (2, 2, 2), (1, 1, 1)), nn.ELU(),
                                 nn.Conv3d(64, 64, (3, 4, 4), (2, 2, 2), (1, 1, 1)), nn.ELU(),
                                 nn.AdaptiveAvgPool3d((1, 1, 1)), nn.Flatten(), nn.Linear(64, latent))

    def forward(self, clip):
        return self.net(clip.permute(0, 2, 1, 3, 4))


def block_mask(x, size, rng, time_len=None):
    """legacy random_block_mask / tube_mask: 무작위 정사각형(영상이면 연속 time_len frame)을 0으로."""
    y = x.clone()
    H = x.shape[-1]
    for i in range(x.shape[0]):
        top, left = int(rng.integers(0, H - size + 1)), int(rng.integers(0, H - size + 1))
        if time_len is None:
            y[i, :, top:top + size, left:left + size] = 0.0
        else:
            t0 = int(rng.integers(0, x.shape[1] - time_len + 1))
            y[i, t0:t0 + time_len, :, top:top + size, left:left + size] = 0.0
    return y


def ema_update(target, online, tau):
    with torch.no_grad():
        for pt, po in zip(target.parameters(), online.parameters()):
            pt.mul_(tau).add_((1 - tau) * po)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(frames=600, batch_size=8)
        total_steps = min(total_steps, 300)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    obs_dim = env.observation_space.shape[0]
    LAT = cfg["latent"]
    print(f"[run] {name} env={ENV_ID} seed={seed} steps={total_steps} frames={cfg['frames']} out={out_dir}", flush=True)

    # [PC] Input  : 3D-conv video encoder e over 8-frame clips, predictor g, EMA target encoder ē
    online = VideoEncoder(LAT).to(device)
    target = copy.deepcopy(online)
    pred = nn.Sequential(nn.Linear(LAT, 128), nn.ELU(), nn.Linear(128, LAT)).to(device)
    params = list(online.parameters()) + list(pred.parameters())
    for p in target.parameters():
        p.requires_grad_(False)
    # [PC] Parameters : gradient steps K, minibatch size B, learning rate α, EMA momentum τ = 0.996
    K, B = total_steps, cfg["batch_size"]
    opt = optim.Adam(params, lr=cfg["lr"])
    # [PC] Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test
    X, A = [], []
    s = reset_env(env, seed)
    for _ in range(cfg["frames"]):
        a = env.action_space.sample()
        X.append(np.asarray(s))
        A.append(a)
        s2, _, terminated, truncated, _ = env.step(a)
        s = reset_env(env) if (terminated or truncated) else s2
    env.close()
    X, A = np.asarray(X), np.asarray(A)
    n_tr = int(len(X) * 0.9)
    get = lambda idx: chw(X[idx], device)          # uint8 → [0, 1] CHW (필요할 때만 GPU로)
    span = cfg.get("span", 1)                      # 한 표본이 쓰는 연속 frame 수
    tr_idx = np.arange(0, n_tr - span)
    te_idx = np.arange(n_tr, len(X) - span)
    tau = cfg.get("ema", 0.996)

    def loss_on(idx, mrng):
        """표본 시작 번호 idx의 손실 (의사코드 forward · loss)."""
        clip = torch.stack([get(idx + k) for k in range(cfg["clip"])], 1)
        # 의사코드 forward: tube-masked clip
        zp = F.layer_norm(pred(online(block_mask(clip, 28, mrng, time_len=4))), (LAT,))
        with torch.no_grad():
            zt = F.layer_norm(target(clip), (LAT,))
        # 의사코드 loss: latent loss
        return F.smooth_l1_loss(zp, zt)

    def test_loss():
        mrng = np.random.default_rng(12345)        # 같은 가림 위치로 비교
        with torch.no_grad():
            parts = [float(loss_on(te_idx[i:i + B], mrng)) for i in range(0, min(len(te_idx), 20 * B), B)]
        return float(np.mean(parts))

    # [PC] Measure the loss on D_test before training (initial loss)
    init_loss = test_loss()
    log = [(0, None, init_loss)]
    print(f"[eval] step=0 test_loss={init_loss:.6f}", flush=True)
    # [PC] for k = 1, K do
    for k in range(1, K + 1):
        # [PC] Sample a minibatch from D_train
        idx = rng.choice(tr_idx, size=B)
        # [PC] c̃ = clip with a random 4-frame × 28 × 28 tube masked;  ẑ = LN(g(e(c̃))),  z = LN(ē(c))
        # [PC] L = smooth-L1(ẑ, sg(z))
        loss = loss_on(idx, rng)
        # [PC] θ ← θ − α ∇_θ L; ē ← τ ē + (1 − τ) e
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema_update(target, online, tau)
        # [PC] every K/10 steps: loss on D_test
        if k % max(1, K // 10) == 0 or k == K:
            tl = test_loss()
            log.append((k, loss.item(), tl))
            print(f"[eval] step={k} train_loss={loss.item():.6f} test_loss={tl:.6f}", flush=True)
    # [PC] Report the final D_test loss and the spread of the target latents (collapse check)
    final = log[-1][2]
    summary = dict(name=name, env=ENV_ID, seed=seed, steps=K, frames=len(X), initial_loss=round(init_loss, 6),
                   final_loss=round(final, 6), loss_ratio=round(final / max(init_loss, 1e-12), 4))
    with torch.no_grad():
        zt = torch.cat([F.layer_norm(target(torch.stack([get(te_idx[i:i + B] + k) for k in range(cfg["clip"])], 1)), (LAT,))
                        for i in range(0, min(len(te_idx), 10 * B), B)])
    summary["latent_std"] = round(float(zt.std(0).mean()), 4)  # 표본 간 퍼짐: 0에 가까우면 붕괴
    summary["wall_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["step", "train_loss", "test_loss"])
        wr.writerows(log)
    finish(out_dir, summary)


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

