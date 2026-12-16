# -*- coding: utf-8 -*-
"""W10. Dreamer V3  ·  Breakout   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Dreamer V2  →  Dreamer V3
바뀐 것   : symlog, unimix, free bits, 백분위 반환 정규화, REINFORCE actor
게임     : ALE/Breakout-v5 
실행     : python Breakout/W10_Dreamer_V3.py --seed 10          (예산 --steps = 환경 step 수 (prefill 포함), 결과: runs/Dreamer_V3_Breakout/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
환경     : ALE Breakout, legacy와 같은 전처리 (frame skip 4, 84 × 84 RGB, 목숨을 잃어도 계속, reset 뒤 FIRE)
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Dreamer V3   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : RSSM with categorical z (8 × 8) with 1% uniform mix (unimix), straight-through; LayerNorm on h; encoder e, decoder, reward head r̂, continue head ĉ;   ◀
    actor π(a | h, z), critic v(h, z) and a slow target critic
Parameters : imagination horizon H, γ, λ, batch B × sequence length L, prefill S, warm-up W, train every U env steps, entropy weight η
Collect D (episodes) with S random steps
Train the world model alone for W steps
while the step budget remains do
    Reset the environment, observe s; (h, z) ← 0
    for each step of the episode do
        Filter (h, z) with e(s); sample a ~ π(· | h, z); execute; store (s, a, r, d) in D
        every U steps:
            Symlog inputs and targets;  world-model loss over a batch of D:  decoder + reward + continue + KL(q ‖ p) clamped by free bits (1), weight 0.5   ◀
            From every posterior state, imagine H steps with the prior and actions from π (actions detached: no gradient through the dynamics)
            λ-returns  G_t = r̂_t + γ ĉ_t ((1 − λ) v_targ(s_{t+1}) + λ G_{t+1}),  G_H = v_targ(s_H)   (r̂ and v through symexp)
            Critic: regress v(s_t) on symlog(G_t)   ◀
            Actor (REINFORCE only): maximize mean(log π(a_t) · sg(A_t / max(1, S))) + η H(π),  A_t = G_t − v_targ(s_t);   ◀
                S = EMA of the 5–95 percentile range of A (return normalization)
            Soft-update the target critic
    end for
end for
Evaluate the final policy (most likely action / mean action) for the evaluation episodes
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


NAME = "Dreamer_V3_Breakout"
ENV_ID = "ALE/Breakout-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=100000, prefill=1500, warmup=100, batch_size=8,
    seq_len=16, horizon=10, buffer_episodes=100, max_episode_steps=200,
    gru_dim=128, embed_dim=128, hidden=128, gamma=0.99,
    lambda_=0.95, lr_world=0.0003, lr_actor=0.0001, lr_critic=0.0001,
    entropy_coef=0.001, critic_tau=0.02, train_every=5, eval_episodes=10,
    stoch_dim=8, stoch_classes=8, unimix=0.01, free_bits=1.0,
    kl_coef=0.5, return_decay=0.99,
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


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


# ======================================================================
# 세계 모델 (의사코드 Input): encoder, RSSM, decoder, 보상·계속 머리
# ======================================================================
ACT = nn.SiLU


def mlp(i, o, hidden, layers=1):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), ACT()]
        d = hidden
    return nn.Sequential(*mods, nn.Linear(d, o))


class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_in, cfg):
        super().__init__()
        H, G, E = cfg["hidden"], cfg["gru_dim"], cfg["embed_dim"]
        self.G, self.cfg = G, cfg
        self.Z, self.K = cfg["stoch_dim"], cfg["stoch_classes"]   # categorical z: Z 변수 × K class
        self.Zf = self.Z * self.K
        self.encoder = ConvEncoder(E)
        self.pre_gru = nn.Sequential(nn.Linear(self.Zf + act_in, H), nn.LayerNorm(H), ACT())
        self.gru_norm = nn.LayerNorm(G)
        self.gru = nn.GRUCell(H, G)
        self.prior_net = mlp(G, self.Zf, H)
        self.post_net = mlp(G + E, self.Zf, H)
        L = G + self.Zf
        self.latent_dim = L
        self.decoder = ConvDecoder(L)
        self.reward = mlp(L, 1, H)
        self.cont = mlp(L, 1, H)

    def init(self, B, device):
        return torch.zeros(B, self.G, device=device), torch.zeros(B, self.Z, self.K, device=device)

    def latent(self, h, z):
        return torch.cat([h, z.reshape(*z.shape[:len(h.shape) - 1], -1)], -1)

    def embed(self, obs):
        return self.encoder(obs)

    def _dist(self, stats):
        probs = F.softmax(stats.reshape(*stats.shape[:-1], self.Z, self.K), -1)
        probs = (1 - self.cfg["unimix"]) * probs + self.cfg["unimix"] / self.K   # unimix
        idx = torch.multinomial(probs.reshape(-1, self.K), 1).view(*probs.shape[:-1])
        z = F.one_hot(idx, self.K).float() + probs - probs.detach()              # straight-through
        return z, probs

    def _gru(self, h, z, a):
        h = self.gru(self.pre_gru(torch.cat([z.reshape(z.shape[0], -1), a], -1)), h)
        h = self.gru_norm(h)
        return h

    def observe(self, h, z, a, e):
        h = self._gru(h, z, a)
        _, prior = self._dist(self.prior_net(h))
        z, post = self._dist(self.post_net(torch.cat([h, e], -1)))
        return h, z, prior, post

    def imagine(self, h, z, a):
        h = self._gru(h, z, a)
        z, _ = self._dist(self.prior_net(h))
        return h, z

    def kl_loss(self, prior, post):
        kl = (post * (torch.log(post + 1e-8) - torch.log(prior + 1e-8))).sum(-1)
        return torch.clamp(kl, min=self.cfg["free_bits"] / self.Z).sum(-1)       # free bits


# ======================================================================
# actor · critic
# ======================================================================
class Actor(nn.Module):
    def __init__(self, L, n_act, hidden):
        super().__init__()
        self.n = n_act
        self.net = nn.Sequential(nn.Linear(L, hidden), ACT(), nn.Linear(hidden, hidden), ACT(), nn.Linear(hidden, n_act))

    def act(self, lat, explore):
        logits = self.net(lat)
        return torch.distributions.Categorical(logits=logits).sample() if explore else logits.argmax(-1)

    def imagine(self, lat):
        """반환: (one-hot 행동, log π, entropy)."""
        logits = self.net(lat)
        d = torch.distributions.Categorical(logits=logits)
        idx = d.sample()
        one = F.one_hot(idx, self.n).float()
        one = one.detach()                                                       # 기울기 없음
        return one, d.log_prob(idx), d.entropy()


class SequenceBuffer:
    def __init__(self, max_episodes):
        self.episodes, self.cur = deque(maxlen=max_episodes), []

    def add(self, s, a, r, term, end):
        self.cur.append((s, a, r, float(term)))
        if end:
            self.episodes.append(self.cur)
            self.cur = []

    def sample(self, B, L, rng):
        o, a, r, d, m = [], [], [], [], []
        for _ in range(B):
            ep = self.episodes[rng.integers(len(self.episodes))]
            st = rng.integers(0, max(1, len(ep) - 1))
            w = ep[st:st + L]
            pad = L - len(w)
            o.append(np.stack([x[0] for x in w] + [np.zeros_like(w[0][0])] * pad))
            a.append(np.stack([x[1] for x in w] + [np.zeros_like(w[0][1])] * pad))
            r.append([x[2] for x in w] + [0.0] * pad)
            d.append([x[3] for x in w] + [1.0] * pad)
            m.append([1.0] * len(w) + [0.0] * pad)
        return np.stack(o), np.stack(a), np.asarray(r, np.float32), np.asarray(d, np.float32), np.asarray(m, np.float32)


class ReturnNormalizer:
    """V3: 5~95 백분위 범위의 EMA, 나누기는 max(1, S)."""

    def __init__(self, decay):
        self.decay, self.scale = decay, 1.0

    def __call__(self, x):
        with torch.no_grad():
            s = max(float(torch.quantile(x, 0.95) - torch.quantile(x, 0.05)), 1.0)
            self.scale = self.decay * self.scale + (1 - self.decay) * s
        return x / max(self.scale, 1.0)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(prefill=200, warmup=5, batch_size=4, seq_len=8, horizon=5)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    obs_dim, act_in = env.observation_space.shape[0], int(env.action_space.n)
    enc_a = lambda a: np.eye(act_in, dtype=np.float32)[int(a)]
    O = lambda x: chw(x, device)                   # uint8 영상 → [0, 1] CHW
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC] Input  : RSSM with categorical z (8 × 8) with 1% uniform mix (unimix), straight-through; LayerNorm on h; encoder e, decoder, reward head r̂, continue head ĉ;
    wm = WorldModel(obs_dim, act_in, cfg).to(device)
    actor = Actor(wm.latent_dim, act_in, cfg["hidden"]).to(device)
    critic = mlp(wm.latent_dim, 1, cfg["hidden"], 2).to(device)
    critic_targ = mlp(wm.latent_dim, 1, cfg["hidden"], 2).to(device)
    critic_targ.load_state_dict(critic.state_dict())
    opt_wm = optim.Adam(wm.parameters(), lr=cfg["lr_world"], eps=1e-5)
    opt_actor = optim.Adam(actor.parameters(), lr=cfg["lr_actor"], eps=1e-5)
    opt_critic = optim.Adam(critic.parameters(), lr=cfg["lr_critic"], eps=1e-5)
    # [PC] Parameters : imagination horizon H, γ, λ, batch B × sequence length L, prefill S, warm-up W, train every U env steps, entropy weight η
    Hz, gamma, lam = cfg["horizon"], cfg["gamma"], cfg["lambda_"]
    normalizer = ReturnNormalizer(cfg["return_decay"])
    D = SequenceBuffer(cfg["buffer_episodes"])

    def train_world():
        o, a, r, d, m = D.sample(cfg["batch_size"], cfg["seq_len"], rng)
        o, a, r, d, m = O(o), T(a), T(r), T(d), T(m)
        B, L = m.shape
        e = wm.embed(o)
        h, z = wm.init(B, device)
        hs, zs, kls = [], [], []
        prev = torch.zeros_like(a[:, 0])
        for t in range(L):
            h, z, prior, post = wm.observe(h, z, prev, e[:, t])
            hs.append(h)
            zs.append(z)
            kls.append(wm.kl_loss(prior, post))
            prev = a[:, t]
        hs, zs = torch.stack(hs, 1), torch.stack(zs, 1)
        lat = wm.latent(hs, zs)
        v = m > 0.5
        lv = lat[v]
        # 의사코드 wm: world-model loss
        rec_loss = F.mse_loss(wm.decoder(lv), o[v])
        rew_loss = F.mse_loss(wm.reward(lv).squeeze(-1), symlog(r[v]))
        cont_loss = F.binary_cross_entropy_with_logits(wm.cont(lv).squeeze(-1), 1.0 - d[v])
        kl_loss = torch.stack(kls, 1)[v].mean()
        loss = rec_loss + rew_loss + cont_loss + cfg["kl_coef"] * kl_loss
        opt_wm.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
        opt_wm.step()
        return hs.detach()[v], zs.detach()[v], loss.item(), kl_loss.item()

    def train_behavior(h, z):
        # 의사코드 imagine: imagination from every posterior state
        lats, ents, logps = [], [], []
        for _ in range(Hz):
            lat = wm.latent(h, z)
            act, logp, ent = actor.imagine(lat)
            lats.append(lat)
            ents.append(ent)
            logps.append(logp)
            h, z = wm.imagine(h, z, act)
        lats.append(wm.latent(h, z))
        S = torch.stack(lats, 1)                       # (n, H+1, L)
        flat = S[:, :-1].reshape(-1, S.shape[-1])
        rew = symexp(wm.reward(flat)).reshape(-1, Hz)
        with torch.no_grad():
            val = symexp(critic_targ(S.reshape(-1, S.shape[-1]))).reshape(-1, Hz + 1)
        cont = torch.sigmoid(wm.cont(flat)).reshape(-1, Hz)
        # 의사코드 lambda: lambda-returns
        G, last = torch.zeros_like(rew), val[:, -1]
        for t in reversed(range(Hz)):
            last = rew[:, t] + gamma * cont[:, t] * ((1 - lam) * val[:, t + 1] + lam * last)
            G[:, t] = last
        # 의사코드 critic: critic regression
        c_in = S[:, :-1].detach().reshape(-1, S.shape[-1])
        c_loss = F.mse_loss(critic(c_in).squeeze(-1), symlog(G.detach().reshape(-1)))
        opt_critic.zero_grad()
        c_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opt_critic.step()
        ent = torch.stack(ents, 1)
        # 의사코드 actor: actor update
        with torch.no_grad():
            base = symexp(critic_targ(c_in).squeeze(-1)).reshape(-1, Hz)
        adv = normalizer(G - base).detach()
        a_loss = -(torch.stack(logps, 1) * adv).mean() - cfg["entropy_coef"] * ent.mean()
        opt_actor.zero_grad()
        a_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        opt_actor.step()
        # 의사코드 target: soft target update
        with torch.no_grad():
            for tp, p in zip(critic_targ.parameters(), critic.parameters()):
                tp.mul_(1 - cfg["critic_tau"]).add_(cfg["critic_tau"] * p)
        return a_loss.item(), c_loss.item()

    # [PC] Collect D (episodes) with S random steps
    s = reset_env(env, seed)
    for _ in range(cfg["prefill"]):
        a = env.action_space.sample()
        s2, r, terminated, truncated, _ = env.step(a)
        D.add(np.asarray(s), enc_a(a), float(r), terminated, terminated or truncated)
        s = reset_env(env) if (terminated or truncated) else s2
    if D.cur:                                      # 끝나지 않은 prefill episode도 저장
        D.episodes.append(D.cur)
        D.cur = []
    # [PC] Train the world model alone for W steps
    for _ in range(cfg["warmup"]):
        _, _, wm_loss, kl = train_world()
    step, a_loss, c_loss = cfg["prefill"], 0.0, 0.0

    def policy(explore):
        state = {}

        def act(obs):
            with torch.no_grad():
                if not state:
                    state["h"], state["z"] = wm.init(1, device)
                    state["a"] = torch.zeros(1, act_in, device=device)
                e = wm.embed(O(obs).unsqueeze(0))
                state["h"], state["z"], _, _ = wm.observe(state["h"], state["z"], state["a"], e)
                a = actor.act(wm.latent(state["h"], state["z"]), explore)[0]
                state["a"] = F.one_hot(a, act_in).float().unsqueeze(0)
                return int(a)
        return act

    # [PC] while the step budget remains do
    while step < total_steps:
        # [PC] Reset the environment, observe s; (h, z) ← 0
        s = reset_env(env)
        act = policy(True)
        ep_ret, ep_len = 0.0, 0
        # [PC] for each step of the episode do
        while True:
            # [PC] Filter (h, z) with e(s); sample a ~ π(· | h, z); execute; store (s, a, r, d) in D
            a = act(s)
            s2, r, terminated, truncated, _ = env.step(a)
            D.add(np.asarray(s), enc_a(a), float(r), terminated, terminated or truncated)
            step += 1
            ep_ret += float(r)
            ep_len += 1
            s = s2
            # [PC] every U steps:
            if step % cfg["train_every"] == 0:
                # [PC] Symlog inputs and targets;  world-model loss over a batch of D:  decoder + reward + continue + KL(q ‖ p) clamped by free bits (1), weight 0.5
                h0, z0, wm_loss, kl = train_world()
                # [PC] From every posterior state, imagine H steps with the prior and actions from π (actions detached: no gradient through the dynamics)
                # [PC] λ-returns  G_t = r̂_t + γ ĉ_t ((1 − λ) v_targ(s_{t+1}) + λ G_{t+1}),  G_H = v_targ(s_H)   (r̂ and v through symexp)
                # [PC] Critic: regress v(s_t) on symlog(G_t)
                # [PC] Actor (REINFORCE only): maximize mean(log π(a_t) · sg(A_t / max(1, S))) + η H(π),  A_t = G_t − v_targ(s_t);
                # [PC] Soft-update the target critic
                a_loss, c_loss = train_behavior(h0, z0)
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, ep_len, is_success(terminated, r))
        if len(rec.returns) % 10 == 0:
            print(f"[dreamer] step={step} ep={len(rec.returns)} return={ep_ret:.1f} wm={wm_loss:.3f} kl={kl:.3f} "
                  f"actor={a_loss:.3f} critic={c_loss:.3f}", flush=True)
    # [PC] Evaluate the final policy (most likely action / mean action) for the evaluation episodes
    rets, succ = [], 0
    for k in range(cfg["eval_episodes"]):
        s, act, ret = reset_env(env, seed + 10_000 + k), policy(False), 0.0
        while True:
            s, r, terminated, truncated, _ = env.step(act(s))
            ret += float(r)
            if terminated or truncated:
                succ += int(is_success(terminated, r))
                break
        rets.append(ret)
    rec.evals.append((step, float(np.mean(rets)), succ / cfg["eval_episodes"]))
    print(f"[eval] mean_return={np.mean(rets):.2f} over {cfg['eval_episodes']} episodes", flush=True)
    env.close()
    torch.save({"wm": wm.state_dict(), "actor": actor.state_dict(), "critic": critic.state_dict()}, os.path.join(out_dir, "model.pt"))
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

