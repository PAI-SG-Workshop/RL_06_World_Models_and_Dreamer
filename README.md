# WG-RL-06 World_Models_and_Dreamer

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol30 Ch04 · Environments: Breakout, CartPole, FrozenLake, HalfCheetah, InvertedPendulum, MountainCar

Latent world models, RSSM, PlaNet, Dreamer V1-V3, JEPA, MuZero.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| M08 | MuZero | - → learned model + MCTS | [CartPole](CartPole/M08_MuZero.py)<br>[FrozenLake](FrozenLake/M08_MuZero.py)<br>[MountainCar](MountainCar/M08_MuZero.py) | Planned | M-09 | V30 04_04 |
| W04 | Latent Representation (autoencoder) | - → compress and reconstruct the state | [Breakout](Breakout/W04_Latent_Representation_AE.py)<br>[HalfCheetah](HalfCheetah/W04_Latent_Representation_AE.py) | Legacy code |  | V30 04_02 |
| W05 | Latent World Model | W03 + W04 → latent dynamics + decoder, reward and done heads | [CartPole](CartPole/W05_Latent_World_Model.py)<br>[HalfCheetah](HalfCheetah/W05_Latent_World_Model.py) | Legacy code |  | V30 04_02 |
| W06 | Gaussian RSSM | W05 → deterministic h_t + stochastic z_t, prior/posterior, KL | [CartPole](CartPole/W06_Gaussian_RSSM.py)<br>[HalfCheetah](HalfCheetah/W06_Gaussian_RSSM.py) | Legacy code |  | V30 04_03 |
| W07 | PlaNet (RSSM + CEM) | W06 → CEM planning in latent space | [CartPole](CartPole/W07_PlaNet.py)<br>[HalfCheetah](HalfCheetah/W07_PlaNet.py) | Legacy code |  | V30 04_04 |
| W08 | Dreamer V1 | W07 → actor-critic in imagination, λ-returns | [Breakout](Breakout/W08_Dreamer_V1.py)<br>[CartPole](CartPole/W08_Dreamer_V1.py)<br>[HalfCheetah](HalfCheetah/W08_Dreamer_V1.py) | Legacy code |  | V30 04_05 |
| W09 | Dreamer V2 | W08 → categorical latents, KL balancing | [Breakout](Breakout/W09_Dreamer_V2.py)<br>[CartPole](CartPole/W09_Dreamer_V2.py)<br>[HalfCheetah](HalfCheetah/W09_Dreamer_V2.py) | Legacy code |  | V30 04_05 |
| W10 | Dreamer V3 | W09 → symlog, unimix, percentile return normalization, REINFORCE actor | [Breakout](Breakout/W10_Dreamer_V3.py)<br>[CartPole](CartPole/W10_Dreamer_V3.py)<br>[HalfCheetah](HalfCheetah/W10_Dreamer_V3.py) | Legacy code |  | V30 04_05 |
| R01 | Autoencoder | - → pixel reconstruction | [Breakout](Breakout/R01_AutoEncoder.py) | Legacy code |  | V30 04_06 |
| R02 | Masked Autoencoder | R01 → masked image → original pixels | [Breakout](Breakout/R02_Masked_AutoEncoder.py) | Legacy code |  | V30 04_06 |
| R03 | I-JEPA | R02 → predict EMA-target latents, no reconstruction | [Breakout](Breakout/R03_I_JEPA.py) | Legacy code |  | V30 04_06 |
| R04 | Temporal JEPA | R03 → past frames → future latent | [Breakout](Breakout/R04_Temporal_JEPA.py) | Legacy code |  | V30 04_06 |
| R05 | Action-conditioned JEPA | R04 → (z_t, a_t) → z_{t+1} | [Breakout](Breakout/R05_Action_conditioned_JEPA.py) | Legacy code |  | V30 04_06 |
| R06 | Multi-horizon JEPA | R05 → H-step chained prediction | [Breakout](Breakout/R06_Multi_horizon_JEPA.py) | Legacy code |  | V30 04_06 |
| R07 | V-JEPA | R03 → 3D-conv video encoder + tube masks | [Breakout](Breakout/R07_V_JEPA.py) | Legacy code |  | V30 04_06 |
| W11 | World Models (Ha & Schmidhuber) | W04 → VAE + MDN-RNN + linear controller trained by CMA-ES | planned: CartPole, Breakout | Planned |  | V30 04_02 |
| W12 | PETS | W03 → probabilistic ensemble dynamics + trajectory sampling + CEM | planned: CartPole, HalfCheetah | Planned |  | V10 07_02 |
| W13 | MBPO | W12 + F12 → short branched model rollouts feed SAC | planned: MountainCarCont, HalfCheetah | Planned |  | V10 07_02 |
| W14 | PILCO | W01 → Gaussian-process dynamics + analytic policy gradient | planned: MountainCarCont, InvertedPendulum | Planned |  | V10 07_02 |
| W15 | TD-MPC | W07 → latent TOLD model + TD value + MPPI planning | planned: CartPole, HalfCheetah | Planned |  | V30 04_04 |
| W16 | TD-MPC2 | W15 → SimNorm latents, discrete-regression values, multi-task scaling | planned: HalfCheetah | Planned |  | V30 04_05 |
| W17 | IRIS | W10 → discrete autoencoder tokens + Transformer world model | planned: Breakout | Planned |  | V30 04_05 |
| W18 | DIAMOND | W10 → pixel diffusion world model + imagined actor-critic | planned: Breakout | Planned |  | V30 04_05 |
| W19 | AlphaZero | - → known-rules MCTS + policy/value network, self-play | planned: FrozenLake | Planned |  | V30 04_04 |
| S01 | Neural ODE (dynamics) | W01 → continuous-time dynamics with an ODE solver | [HalfCheetah](HalfCheetah/S01_Neural_ODE.py)<br>[InvertedPendulum](InvertedPendulum/S01_Neural_ODE.py) | Planned |  | V10 07_01 |
| S02 | HNN (Hamiltonian NN) | S01 → energy-conserving dynamics from a learned Hamiltonian | [InvertedPendulum](InvertedPendulum/S02_HNN.py) | Planned |  | V10 07_01 |
| S03 | Deep Koopman | W01 → linear latent transition in a learned embedding | [HalfCheetah](HalfCheetah/S03_Deep_Koopman.py)<br>[InvertedPendulum](InvertedPendulum/S03_Deep_Koopman.py) | Planned |  | V10 07_01 |
| S04 | Deep Kalman Filter | W06 → nonlinear Gaussian state-space model with variational inference | [HalfCheetah](HalfCheetah/S04_Deep_Kalman_Filter.py)<br>[InvertedPendulum](InvertedPendulum/S04_Deep_Kalman_Filter.py) | Planned |  | V10 07_01 |
| S05 | VRNN | W06 → per-step VAE latent inside an RNN | [HalfCheetah](HalfCheetah/S05_VRNN.py)<br>[InvertedPendulum](InvertedPendulum/S05_VRNN.py) | Planned |  | V10 07_01 |

20 of 29 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| Action_conditioned_JEPA_Breakout | 5 | - | - | - | - |
| AutoEncoder_Breakout | 5 | - | - | - | - |
| Deep_Kalman_Filter_HalfCheetah | 5 | - | - | - | - |
| Deep_Kalman_Filter_InvertedPendulum | 5 | - | - | - | - |
| Deep_Koopman_HalfCheetah | 5 | - | - | - | - |
| Deep_Koopman_InvertedPendulum | 5 | - | - | - | - |
| Dreamer_V1_Breakout | 5 | 0/5 | - | 0.750 | - |
| Dreamer_V1_CartPole | 5 | 0/5 | - | 160.542 | - |
| Dreamer_V1_HalfCheetah | 5 | 0/5 | - | 1399.359 | - |
| Dreamer_V2_Breakout | 5 | 0/5 | - | 0.940 | - |
| Dreamer_V2_CartPole | 5 | 0/5 | - | 313.994 | - |
| Dreamer_V2_HalfCheetah | 5 | 0/5 | - | 1389.288 | - |
| Dreamer_V3_Breakout | 5 | 0/5 | - | 1.272 | - |
| Dreamer_V3_CartPole | 5 | 0/5 | - | 232.000 | - |
| Dreamer_V3_HalfCheetah | 5 | 0/5 | - | 1654.044 | - |
| Gaussian_RSSM_CartPole | 5 | 0/5 | - | 188.190 | - |
| Gaussian_RSSM_HalfCheetah | 5 | 0/5 | - | -258.717 | - |
| HNN_InvertedPendulum | 5 | - | - | - | - |
| I_JEPA_Breakout | 5 | - | - | - | - |
| Latent_Representation_AE_Breakout | 5 | - | - | - | - |
| Latent_Representation_AE_HalfCheetah | 5 | - | - | - | - |
| Latent_World_Model_CartPole | 5 | 0/5 | - | 409.654 | - |
| Latent_World_Model_HalfCheetah | 5 | 0/5 | - | -163.895 | - |
| Masked_AutoEncoder_Breakout | 5 | - | - | - | - |
| MuZero_CartPole | 5 | 0/5 | - | 227.600 | - |
| MuZero_FrozenLake | 5 | 0/5 | - | 0.008 | - |
| MuZero_MountainCar | 5 | 0/5 | - | -200.000 | - |
| Multi_horizon_JEPA_Breakout | 5 | - | - | - | - |
| Neural_ODE_HalfCheetah | 5 | - | - | - | - |
| Neural_ODE_InvertedPendulum | 5 | - | - | - | - |
| PlaNet_CartPole | 5 | 0/5 | - | 250.294 | - |
| PlaNet_HalfCheetah | 5 | 0/5 | - | -15.244 | - |
| Temporal_JEPA_Breakout | 5 | - | - | - | - |
| VRNN_HalfCheetah | 5 | - | - | - | - |
| VRNN_InvertedPendulum | 5 | - | - | - | - |
| V_JEPA_Breakout | 5 | - | - | - | - |

Source: results/summary.csv; curves: results/curves/

## Learning check (1 seed, about 25% of the full budget)

A quick check that each model learns at all; not a benchmark result. Full tuning (seeds 0-2) and report runs (seeds 10-14) are planned for 2027.

| Run | Seed | First 10% mean | Final mean | Verdict | Basis |
|---|---|---|---|---|---|
| Action_conditioned_JEPA_Breakout | 1 | 0.737 | 0.0 | needs tuning (2027) | test loss 0.7372 -> 2e-06, latent_std 0.0006 |
| AutoEncoder_Breakout | 1 | 0.186 | 0.0 | learns | test loss 0.1857 -> 7.6e-05 (mean-image 0.000723) |
| Deep_Kalman_Filter_HalfCheetah | 1 | 1.036 | 0.122 | learns | test loss 1.036 -> 0.1216 (mean-image 1.743) |
| Deep_Kalman_Filter_InvertedPendulum | 1 | 1.003 | 0.8 | needs tuning (2027) | test loss 1.003 -> 0.7998 (mean-image 1.327) |
| Deep_Koopman_HalfCheetah | 1 | 1.048 | 0.156 | learns | test loss 1.048 -> 0.1558 (mean-image 1.743) |
| Deep_Koopman_InvertedPendulum | 1 | 0.981 | 0.27 | learns | test loss 0.9809 -> 0.2702 (mean-image 1.327) |
| Dreamer_V1_Breakout | 1 | 0.167 | 0.54 | learns | gain +0.37 |
| Dreamer_V1_CartPole | 1 | 29.267 | 171.77 | learns | gain +142.50 |
| Dreamer_V1_HalfCheetah | 1 | -493.681 | 618.436 | learns | gain +1112.12 |
| Dreamer_V2_Breakout | 1 | 0.364 | 0.84 | learns | gain +0.48 |
| Dreamer_V2_CartPole | 1 | 52.818 | 220.62 | learns | gain +167.80 |
| Dreamer_V2_HalfCheetah | 1 | -498.07 | 255.827 | learns | gain +753.90 |
| Dreamer_V3_Breakout | 1 | 1.143 | 1.05 | needs tuning (2027) | gain -0.09 |
| Dreamer_V3_CartPole | 1 | 24.526 | 110.59 | learns | gain +86.06 |
| Dreamer_V3_HalfCheetah | 1 | -285.964 | 873.385 | learns | gain +1159.35 |
| Gaussian_RSSM_CartPole | 1 | 77.8 | 125.324 | learns | gain +47.52 |
| Gaussian_RSSM_HalfCheetah | 1 | -307.826 | -294.901 | needs tuning (2027) | gain +12.92 |
| HNN_InvertedPendulum | 1 | 1.329 | 0.062 | learns | test loss 1.329 -> 0.06224 (mean-image 1.327) |
| I_JEPA_Breakout | 1 | 0.824 | 0.0 | needs tuning (2027) | test loss 0.8241 -> 2e-06, latent_std 0.001 |
| Latent_Representation_AE_Breakout | 1 | 0.186 | 0.0 | learns | test loss 0.1857 -> 7.7e-05 (mean-image 0.000723) |
| Latent_Representation_AE_HalfCheetah | 1 | 1.005 | 0.263 | learns | test loss 1.005 -> 0.2631 (mean-image 1.013) |
| Latent_World_Model_CartPole | 1 | 359.6 | 302.75 | needs tuning (2027) | gain -56.85 |
| Latent_World_Model_HalfCheetah | 1 | -268.871 | -270.429 | needs tuning (2027) | gain -1.56 |
| Masked_AutoEncoder_Breakout | 1 | 0.186 | 0.0 | learns | test loss 0.1857 -> 0.000178 (mean-image 0.000723) |
| Multi_horizon_JEPA_Breakout | 1 | 0.739 | 0.0 | needs tuning (2027) | test loss 0.7388 -> 1e-06, latent_std 0.0008 |
| MuZero_CartPole | 1 | 21.308 | 118.78 | learns | gain +97.47 |
| MuZero_FrozenLake | 1 | 0.0 | 0.0 | needs tuning (2027) | gain +0.00 |
| MuZero_MountainCar | 1 | -200.0 | -200.0 | needs tuning (2027) | gain +0.00 |
| Neural_ODE_HalfCheetah | 1 | 1.754 | 0.132 | learns | test loss 1.754 -> 0.1324 (mean-image 1.743) |
| Neural_ODE_InvertedPendulum | 1 | 1.415 | 0.058 | learns | test loss 1.415 -> 0.0577 (mean-image 1.327) |
| PlaNet_CartPole | 1 | 105.0 | 134.657 | learns | gain +29.66 |
| PlaNet_HalfCheetah | 1 | -17.523 | -15.736 | learns | gain +1.79 |
| Temporal_JEPA_Breakout | 1 | 0.64 | 0.0 | needs tuning (2027) | test loss 0.6399 -> 3.8e-05, latent_std 0.0094 |
| V_JEPA_Breakout | 1 | 0.761 | 0.0 | needs tuning (2027) | test loss 0.7607 -> 1e-06, latent_std 0.0001 |
| VRNN_HalfCheetah | 1 | 1.042 | 0.094 | learns | test loss 1.042 -> 0.09405 (mean-image 1.743) |
| VRNN_InvertedPendulum | 1 | 1.002 | 0.169 | learns | test loss 1.002 -> 0.1687 (mean-image 1.327) |

24 of 36 runs learn. Source: results/learning_check.csv

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-06_World_Models_and_Dreamer
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.
- The files are converted from the working group's earlier single-script versions (Dreamer V1–V3, RSSM, PlaNet, JEPA); hyperparameters follow those scripts. Only `terminated` is used as the end of an episode in the targets.
- World models and Dreamer: `--steps` counts environment steps including the random prefill. Breakout uses the ALE preprocessing of the original scripts (frame skip 4, 84 × 84 RGB, no episode end on life loss, FIRE after reset) and episodes capped at 200 agent steps; Breakout has no reward threshold, so only the learning curve is judged.
- Representation learning (W04, R01–R07) uses no reward: `--steps` counts gradient steps on random-action frames, the last 10% are held out, and the learning check requires the held-out loss to halve, the autoencoders to beat the mean-image baseline and the JEPA target latents not to collapse (`latent_std` >= 0.05).
- Learned dynamics (S01–S05: Neural ODE, HNN, Deep Koopman, Deep Kalman Filter, VRNN) use no reward: data are episodes of a noisy rule policy (InvertedPendulum) or random actions (HalfCheetah), the last 10% of the episodes are held out, `--steps` counts gradient steps, and the learning check requires the held-out 16-step open-loop prediction error (normalized MSE, after 8 context states) to halve and to beat the no-change baseline. HNN uses the generalized velocities in place of canonical momenta and adds learned damping and an input map (port-Hamiltonian form).

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### M08 MuZero

Parent: - · Change: learned model + MCTS

```text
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
```

### W04 Latent Representation (autoencoder)

Parent: - · Change: compress and reconstruct the state

```text
Input  : encoder e, decoder d
Parameters : gradient steps K, minibatch size B, learning rate α
Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test
Measure the loss on D_test before training (initial loss)
for k = 1, K do
    Sample a minibatch from D_train
    x̂ = d(e(x))   ◀
    L = ‖x̂ − x‖²   ◀
    θ ← θ − α ∇_θ L
    every K/10 steps: loss on D_test
end for
Report the final D_test loss and the loss of the mean-image baseline
```

### W05 Latent World Model

Parent: W03 + W04 · Change: latent dynamics + decoder, reward and done heads

```text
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
```

### W06 Gaussian RSSM

Parent: W05 · Change: deterministic h_t + stochastic z_t, prior/posterior, KL

```text
Input  : RSSM  h_t = GRU(h_{t−1}, z_{t−1}, a_{t−1}),  prior p(z_t | h_t),  posterior q(z_t | h_t, e(s_t))  (Gaussian z);   ◀
    heads on (h, z): ŝ, r̂, ĉ
Parameters : planning horizon H, candidates N, prefill steps S, batch B × sequence length L, free nats, γ
Collect D (episodes) with S random steps; normalize observations with the mean and std of the prefill
Pretrain the model on sequences of D
while the step budget remains do   (one planning episode per iteration)
    Reset the environment, observe s; (h, z) ← 0
    for each step of the episode (until terminated or truncated) do
        Filter: h ← GRU(h, z, a_prev),  z ~ q(z | h, e(s))   ◀
        Sample N action sequences (a_1 … a_H) uniformly at random
        Roll each through the prior from (h, z): score = Σ_k γ^k alive_k r̂,  alive_{k+1} = alive_k (1 − σ(ĉ))   ◀
        Execute it; observe r, s', d; store in the current episode of D;  s ← s', a_prev ← a
    end for
    Train on B sequences of length L from D (u per collected step):   ◀
        L = Σ_t [‖ŝ_t − s_t‖² + (r̂_t − r_t)² + BCE(ĉ_t, d_t) + max(KL(q ‖ p), free nats)]
end for
```

### W07 PlaNet (RSSM + CEM)

Parent: W06 · Change: CEM planning in latent space

```text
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
```

### W08 Dreamer V1

Parent: W07 · Change: actor-critic in imagination, λ-returns

```text
Input  : RSSM with Gaussian z (32 dims), reparameterized; encoder e, decoder, reward head r̂, continue head ĉ;   ◀
    actor π(a | h, z), critic v(h, z) and a slow target critic
Parameters : imagination horizon H, γ, λ, batch B × sequence length L, prefill S, warm-up W, train every U env steps, entropy weight η
Collect D (episodes) with S random steps
Train the world model alone for W steps
while the step budget remains do
    Reset the environment, observe s; (h, z) ← 0
    for each step of the episode do
        Filter (h, z) with e(s); sample a ~ π(· | h, z); execute; store (s, a, r, d) in D
        every U steps:
            world-model loss over a batch of D:  decoder + reward + continue + KL(q ‖ p) clamped below by free nats (3)   ◀
            From every posterior state, imagine H steps with the prior and actions from π
            λ-returns  G_t = r̂_t + γ ĉ_t ((1 − λ) v_targ(s_{t+1}) + λ G_{t+1}),  G_H = v_targ(s_H)
            Critic: regress v(s_t) on G_t   ◀
            Actor (pathwise): maximize mean G_t by backpropagating through the imagined rollout   ◀
                (Gumbel-softmax actions for discrete actions, reparameterized Gaussian + tanh for continuous) + η H(π)
            Soft-update the target critic
    end for
end for
Evaluate the final policy (most likely action / mean action) for the evaluation episodes
```

### W09 Dreamer V2

Parent: W08 · Change: categorical latents, KL balancing

```text
Input  : RSSM with categorical z (8 variables × 8 classes), straight-through; encoder e, decoder, reward head r̂, continue head ĉ;   ◀
    actor π(a | h, z), critic v(h, z) and a slow target critic
Parameters : imagination horizon H, γ, λ, batch B × sequence length L, prefill S, warm-up W, train every U env steps, entropy weight η, mixing weight ρ
Collect D (episodes) with S random steps
Train the world model alone for W steps
while the step budget remains do
    Reset the environment, observe s; (h, z) ← 0
    for each step of the episode do
        Filter (h, z) with e(s); sample a ~ π(· | h, z); execute; store (s, a, r, d) in D
        every U steps:
            world-model loss over a batch of D:  decoder + reward + continue + KL balancing: α KL(sg(q) ‖ p) + (1 − α) KL(q ‖ sg(p)), α = 0.8, each clamped by free nats   ◀
            From every posterior state, imagine H steps with the prior and actions from π
            λ-returns  G_t = r̂_t + γ ĉ_t ((1 − λ) v_targ(s_{t+1}) + λ G_{t+1}),  G_H = v_targ(s_H)
            Critic: regress v(s_t) on G_t   ◀
            Actor: maximize ρ · mean(log π(a_t) · sg(G_t − v(s_t))) + (1 − ρ) · mean(G_t) + η H(π)   ◀
                (REINFORCE mixed with dynamics backprop; ρ = 0.5 for CartPole and Breakout, 0 for HalfCheetah)
            Soft-update the target critic
    end for
end for
Evaluate the final policy (most likely action / mean action) for the evaluation episodes
```

### W10 Dreamer V3

Parent: W09 · Change: symlog, unimix, percentile return normalization, REINFORCE actor

```text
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
```

### R01 Autoencoder

Parent: - · Change: pixel reconstruction

```text
Input  : encoder e, decoder d
Parameters : gradient steps K, minibatch size B, learning rate α
Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test
Measure the loss on D_test before training (initial loss)
for k = 1, K do
    Sample a minibatch from D_train
    x̂ = d(e(x))   ◀
    L = ‖x̂ − x‖²   ◀
    θ ← θ − α ∇_θ L
    every K/10 steps: loss on D_test
end for
Report the final D_test loss and the loss of the mean-image baseline
```

### R02 Masked Autoencoder

Parent: R01 · Change: masked image → original pixels

```text
Input  : encoder e, decoder d
Parameters : gradient steps K, minibatch size B, learning rate α
Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test
Measure the loss on D_test before training (initial loss)
for k = 1, K do
    Sample a minibatch from D_train
    x̃ = x with one random square block set to 0 (28 × 28);  x̂ = d(e(x̃))   ◀
    L = ‖x̂ − x‖²   (original pixels)   ◀
    θ ← θ − α ∇_θ L
    every K/10 steps: loss on D_test
end for
Report the final D_test loss and the loss of the mean-image baseline
```

### R03 I-JEPA

Parent: R02 · Change: predict EMA-target latents, no reconstruction

```text
Input  : online encoder e, predictor g, EMA target encoder ē (no decoder)
Parameters : gradient steps K, minibatch size B, learning rate α, EMA momentum τ = 0.996
Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test
Measure the loss on D_test before training (initial loss)
for k = 1, K do
    Sample a minibatch from D_train
    x̃ = x with a random 32 × 32 block masked;  ẑ = LN(g(e(x̃))),  z = LN(ē(x))   ◀
    L = smooth-L1(ẑ, sg(z))   ◀
    θ ← θ − α ∇_θ L; ē ← τ ē + (1 − τ) e
    every K/10 steps: loss on D_test
end for
Report the final D_test loss and the spread of the target latents (collapse check)
```

### R04 Temporal JEPA

Parent: R03 · Change: past frames → future latent

```text
Input  : online encoder e + GRU over the past 4 frames, predictor g, EMA target encoder ē
Parameters : gradient steps K, minibatch size B, learning rate α, EMA momentum τ = 0.996
Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test
Measure the loss on D_test before training (initial loss)
for k = 1, K do
    Sample a minibatch from D_train
    ẑ = LN(g(GRU(e(x_{t−3}), …, e(x_t)))),  z = LN(ē(x_{t+1}))   ◀
    L = smooth-L1(ẑ, sg(z))   ◀
    θ ← θ − α ∇_θ L; ē ← τ ē + (1 − τ) e
    every K/10 steps: loss on D_test
end for
Report the final D_test loss and the spread of the target latents (collapse check)
```

### R05 Action-conditioned JEPA

Parent: R04 · Change: (z_t, a_t) → z_{t+1}

```text
Input  : online encoder e, action-conditioned predictor g(z, a), EMA target encoder ē
Parameters : gradient steps K, minibatch size B, learning rate α, EMA momentum τ = 0.996
Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test
Measure the loss on D_test before training (initial loss)
for k = 1, K do
    Sample a minibatch from D_train
    ẑ = LN(g(e(x_t), a_t)),  z = LN(ē(x_{t+1}))   ◀
    L = smooth-L1(ẑ, sg(z))   ◀
    θ ← θ − α ∇_θ L; ē ← τ ē + (1 − τ) e
    every K/10 steps: loss on D_test
end for
Report the final D_test loss and the spread of the target latents (collapse check)
```

### R06 Multi-horizon JEPA

Parent: R05 · Change: H-step chained prediction

```text
Input  : online encoder e, latent dynamics g(z, a), EMA target encoder ē
Parameters : gradient steps K, minibatch size B, learning rate α, EMA momentum τ = 0.996
Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test
Measure the loss on D_test before training (initial loss)
for k = 1, K do
    Sample a minibatch from D_train
    z_0 = e(x_t); z_k = g(z_{k−1}, a_{t+k−1}) for k = 1 … H (H = 8)   ◀
    L = Σ_k w_k smooth-L1(LN(z_k), sg(LN(ē(x_{t+k})))),  w_k ∝ 1/k   ◀
    θ ← θ − α ∇_θ L; ē ← τ ē + (1 − τ) e
    every K/10 steps: loss on D_test
end for
Report the final D_test loss and the spread of the target latents (collapse check)
```

### R07 V-JEPA

Parent: R03 · Change: 3D-conv video encoder + tube masks

```text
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
```

### S01 Neural ODE (dynamics)

Parent: W01 · Change: continuous-time dynamics with an ODE solver

```text
Input  : vector field f_θ(s, a) = ds/dt;  one step ŝ' = RK4(f_θ, s, a) with step 1 (normalized time)   ◀
Parameters : gradient steps K, batch size, learning rate, context C, horizon H
D ← episodes of a noisy rule policy (InvertedPendulum) or random actions (HalfCheetah); last 10% for test
Normalize states by the training mean and std, actions by the action bound
for k = 1, K do
    Sample a minibatch of trajectory segments
    L = mean over k of ‖ŝ_{t+k} − s_{t+k}‖²,  ŝ_{t+k} = RK4(f_θ, ŝ_{t+k−1}, a_{t+k−1})  (k-step unroll)   ◀
    Gradient step on L (Adam, gradient norm clipped)
    every N steps: open-loop error on test segments: from s_C roll the model H steps with the actions (its own predictions fed back)
end for
Report the error before training, after training and of the no-change baseline (last state held)
```

### S02 HNN (Hamiltonian NN)

Parent: S01 · Change: energy-conserving dynamics from a learned Hamiltonian

```text
Input  : Hamiltonian H_θ(q, p) (scalar), input map G_θ(q), damping r ≥ 0;  s = (q, p) (p ≈ generalized velocity)   ◀
    dq/dt = ∂H/∂p,  dp/dt = −∂H/∂q − r ⊙ ∂H/∂p + G_θ(q) a;  one step = RK4
Parameters : gradient steps K, batch size, learning rate, context C, horizon H
D ← episodes of a noisy rule policy (InvertedPendulum) or random actions (HalfCheetah); last 10% for test
Normalize states by the training mean and std, actions by the action bound
for k = 1, K do
    Sample a minibatch of trajectory segments
    L = mean over k of ‖ŝ_{t+k} − s_{t+k}‖² with the Hamiltonian field (∂H by automatic differentiation)   ◀
    Gradient step on L (Adam, gradient norm clipped)
    every N steps: open-loop error on test segments: from s_C roll the model H steps with the actions (its own predictions fed back)
end for
Report the error before training, after training and of the no-change baseline (last state held)
```

### S03 Deep Koopman

Parent: W01 · Change: linear latent transition in a learned embedding

```text
Input  : encoder φ(s) = [s, φ'(s)], linear latent dynamics z' = K z + B a, decoder ψ(z)   ◀
Parameters : gradient steps K, batch size, learning rate, context C, horizon H
D ← episodes of a noisy rule policy (InvertedPendulum) or random actions (HalfCheetah); last 10% for test
Normalize states by the training mean and std, actions by the action bound
for k = 1, K do
    Sample a minibatch of trajectory segments
    L = ‖ψ(φ(s_t)) − s_t‖² + mean_k ‖ψ(z_{t+k}) − s_{t+k}‖² + w mean_k ‖z_{t+k} − φ(s_{t+k})‖²,   ◀
        z_{t+k} = K z_{t+k−1} + B a_{t+k−1},  z_t = φ(s_t)
    Gradient step on L (Adam, gradient norm clipped)
    every N steps: open-loop error on test segments: from s_C roll the model H steps with the actions (its own predictions fed back)
end for
Report the error before training, after training and of the no-change baseline (last state held)
```

### S04 Deep Kalman Filter

Parent: W06 · Change: nonlinear Gaussian state-space model with variational inference

```text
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
```

### S05 VRNN

Parent: W06 · Change: per-step VAE latent inside an RNN

```text
Input  : GRU state h_t; prior p(z_t | h_{t−1}), inference q(z_t | s_t, h_{t−1}), generation p(s_t | z_t, h_{t−1}),   ◀
    h_t = GRU(h_{t−1}, [φ_s(s_t), φ_z(z_t), a_t])
Parameters : gradient steps K, batch size, learning rate, context C, horizon H
D ← episodes of a noisy rule policy (InvertedPendulum) or random actions (HalfCheetah); last 10% for test
Normalize states by the training mean and std, actions by the action bound
for k = 1, K do
    Sample a minibatch of trajectory segments
    L = −ELBO / T = (1/T) Σ_t [−E_q log p(s_t | z_t, h_{t−1}) + KL(q(z_t | s_t, h_{t−1}) ‖ p(z_t | h_{t−1}))]   ◀
    Gradient step on L (Adam, gradient norm clipped)
    every N steps: open-loop error on test segments: from the first C states: infer z (mean), then roll the transition mean H steps with the actions
end for
Report the error before training, after training and of the no-change baseline (last state held)
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
