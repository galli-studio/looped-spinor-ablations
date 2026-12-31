# Looped Spinor & Möbius Ablations (5-Seed Pure-NumPy Probes)

Fast, zero-dependency (**NumPy only**, ~60 seconds on any laptop CPU) 5-seed mechanistic ablation note testing four concrete hypotheses around **looped Conformal Möbius / Poincaré $\mathbb{B}^3$ / Spinor networks**, **zero-shot 3-bit `NF3` quantization**, **$K = \infty$ Certified Argmax**, and **implicit Floquet differentiation**.

> **Honest Scope Notice:** These are controlled, small-scale pure-NumPy probes ($D \in \{18, 24, 32\}$, `SEEDS = 42..46`, analytical VJPs verified by finite differences to `< 5.3e-10`) designed to cleanly isolate mathematical mechanisms - **not** 100M-parameter GPU language model claims. We intentionally report both strong positive findings **and** three clear boundary/negative results where an intuitive theory broke down in real Adam training.

![Spectral-Norm Contraction Phase Transition](assets/spectral_cap_phase_transition.png)

---

## Quick Reproduction

```bash
pip install -r requirements.txt   # numpy only
python3 run_all.py                # verifies all 7 VJPs, runs Exp 1-4 (~60s CPU), regenerates SVG
```

---

## Key Finding (Exp 1): Spectral-Norm Contraction ($\rho_{\mathrm{op}} < 1$) - Not Geometry Alone - Unlocks Lossless 3-Bit `NF3` Loops & $K = \infty$ Certified Argmax

In synthetic fixed-matrix tests, Conformal Möbius $S^{D-1}$ looks far more robust to 3-bit quantization than Euclidean `Post-RMSNorm`. **Plot twist in real Adam training:** unconstrained Adam pushes *both* architectures to Jacobian operator norm $\rho_{\mathrm{op}} \approx 1.15\text{-}1.20 > 1$, and *both* collapse to `43-52%` under `8×` test-time loop extrapolation (`K = 8 → 64`) with `0%` certified predictions.

Adding a **1-line spectral-norm cap** (`||W||_2 <= cap`) to keep $\rho_{\mathrm{op}} < 1$ triggers a sharp phase transition across **both** architectures and **both** teacher regimes (0 soundness violations across every certified test sample):

### Hard Non-Reciprocal Teacher (`||W_t||_2 = 1.50`, `65%` skew-curl, 5 seeds)

| Architecture | `||W||₂` Cap | `FP32@8` | `FP32@64` | `INT8@64` | `NF4@64` | **`3-bit NF3@64`** | `NF3` Parity | `rho_op` | **`Cert%` ($K=\infty$)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conformal Möbius | `None` | `71.70%` | `45.80%` | `45.75%` | `46.85%` | `45.90%` | `73.35%` | `1.202` | `0.0%` |
| Conformal Möbius | `0.70` | `69.70%` | `61.15%` | `61.20%` | `61.75%` | `61.45%` | `93.75%` | `0.973` | `7.5%` |
| Conformal Möbius | `0.50` | `70.55%` | `65.60%` | `65.65%` | `65.90%` | `65.70%` | `95.50%` | `0.944` | `25.0%` |
| **Conformal Möbius** | **`0.30`** | `71.00%` | `69.70%` | `69.75%` | `69.90%` | **`69.80%` (`+23.9 pp`)** | **`97.30%`** | **`0.905`** | **`51.2%`** |
| Post-RMSNorm | `None` | `71.70%` | `45.95%` | `46.15%` | `46.35%` | `43.30%` | `70.00%` | `1.188` | `0.0%` |
| **Post-RMSNorm** | **`0.30`** | `70.70%` | `69.70%` | `69.75%` | `69.55%` | **`69.75%` (`+26.5 pp`)** | **`97.20%`** | **`0.912`** | **`51.9%`** |

### Medium Teacher (`||W_t||_2 = 0.90`, `45%` skew-curl, 5 seeds)

| Architecture | `||W||₂` Cap | `FP32@8` | `FP32@64` | `INT8@64` | `NF4@64` | **`3-bit NF3@64`** | `NF3` Parity | `rho_op` | **`Cert%` ($K=\infty$)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conformal Möbius | `None` | `72.85%` | `51.75%` | `51.50%` | `53.85%` | `49.75%` | `73.35%` | `1.159` | `0.0%` |
| **Conformal Möbius** | **`0.30`** | **`76.00%`** | `75.80%` | `75.80%` | `75.55%` | **`75.70%` (`+26.0 pp`)** | **`97.95%`** | **`0.837`** | **`73.8%`** |
| Post-RMSNorm | `None` | `73.90%` | `54.55%` | `54.40%` | `54.55%` | `51.50%` | `77.05%` | `1.153` | `0.0%` |
| **Post-RMSNorm** | **`0.30`** | **`76.05%`** | `75.75%` | `75.75%` | `75.65%` | **`75.70%` (`+24.2 pp`)** | **`98.05%`** | **`0.851`** | **`75.0%`** |

**Takeaway:** Once $\rho_{\mathrm{op}} < 1$, the quantization gap between `FP32@64`, `INT8@64`, `NF4_G32@64`, and **3-bit `NF3_G16@64`** essentially vanishes (`0.0-0.1 pp`), Top-1 parity reaches **`97-98%`**, and **`51-75%`** of test items carry a mathematically **`100%`-sound infinite-loop ($K = \infty$) Certified Argmax** bound (`||x_q^* - x^*|| <= eps / (1 - rho_op)`).

---

## Three Honest Boundary / Negative Results in Real Training

### Exp 2: Unregularized Implicit `Floquet-GMRES` Loses to `Huginn-2cyc` in Live Training

Although solving $(I - M^\top)\lambda = g$ with matrix-free GMRES beats truncated backprop (`Huginn`) by `18×` at a single *already-converged* non-normal limit cycle, **in live Adam training unregularized GMRES loses cleanly to `Huginn-2cyc`** - and more GMRES steps (`10` vs `6`) make it **4.8× worse**:

| Method (`5 Seeds`, $O(1)$ mem except BPTT) | Converged Period-2 (`||Φ₂(s)-s|| = 7.04e-3`) | Quasi-Periodic Curl (`||Φ₂(s)-s|| = 4.56e-1`) |
|---|---:|---:|
| `Huginn-1cyc (2 ticks, O(1))` | `MSE 0.000462 ± 0.000292` | `MSE 0.016538 ± 0.000931` |
| **`Huginn-2cyc (4 ticks, O(1))`** | **`MSE 0.000172 ± 0.000050`** 🏆 | **`MSE 0.015415 ± 0.000429`** 🏆 |
| `Floquet-GMRES (6 VJPs, O(1))` | `MSE 0.000654 ± 0.000135` | `MSE 0.025006 ± 0.009786` |
| `Floquet-GMRES (10 VJPs, O(1))` | `MSE 0.003343 ± 0.000961` | `MSE 0.039943 ± 0.017710` |
| `Full BPTT (24 ticks, O(K))` | `MSE 0.001318 ± 0.000475` | `MSE 0.017149 ± 0.000519` |

**Why:** During training, student weights drift near bifurcations ($\lambda(M) \approx 1$ or $> 1$). Unregularized $(I - M^\top)^{-1}$ amplifies near-singular modes into gradient spikes, whereas detached warmup + 2-cycle truncated BPTT (`Huginn-2cyc`) acts as implicit Tikhonov damping (consistent with Jacobian-Free Backprop / Fung et al. 2022).

---

### Exp 3: Free Poincaré $\mathbb{B}^3$ Doubles Unsupervised Radial Tree Separation vs. Garanin Clamp - But Ties `Sphere (S^2)^8` on Small Trees

On a 16-leaf hierarchical tree (`4 coarse × 4 leaves`, half clear/deep, half noisy/ambiguous, **zero supervision on radius**):

| Architecture (`5 Seeds`) | Leaf Acc | Coarse Acc | `3-bit NF3` Leaf | `Δr(deep − ambig)` |
|---|---:|---:|---:|---:|
| `Sphere (S^2)^8 (no radius)` | `78.28% ± 1.51` | `92.23%` | `77.73%` | `+0.0000` |
| `Poincaré B^3 + Garanin Clamp` | `77.73% ± 2.07` | `90.90%` | `75.59%` | `+0.0124` |
| **`Poincaré B^3 Free Trapping`** | `77.77% ± 1.90` | `91.45%` | `77.34%` | **`+0.0246`** *(2× stronger)* |

**Takeaway:** Removing longitudinal Garanin shell clamping doubles spontaneous radial hierarchy (`+0.0124 → +0.0246`) and recovers `+1.75 pp` under 3-bit `NF3`. However, on a small 16-leaf tree with a flat Euclidean linear readout, `(S^2)^8` still matches or slightly edges out Poincaré accuracy; hyperbolic volume only wins on accuracy when tree branching outstrips ambient dimension ($b^d \gg D$) or with a native hyperbolic readout.

---

### Exp 4: Emergent Thomas-Wigner Precession ($\omega = 0$) Is Real Algebraically (`18.18°`), But $O(v^2)$ Cannot Replace Explicit $O(v)$ `Rot3` on Strongly Precessing 3D Spins

In $\mathfrak{so}(D,1) = \mathfrak{so}(D) \oplus \mathfrak{p}$, non-collinear boosts generate exact Thomas-Wigner $\mathrm{SO}(3)$ gyration (`18.1806°` at $\sqrt{c}\|v\| = 0.40$, `||G^T G - I|| = 6.59e-10`) even at $\omega \equiv 0$. Yet in real 5-seed training on a strongly precessing 3D spin teacher (exact iso-parameter parity `2·D²`):

| Architecture (`5 Seeds`, iso-param `2·D²`) | Test MSE | Cosine Sim | Time / Seed |
|---|---:|---:|---:|
| `Fused Boost (ω = 0, no TW)` | `0.19525 ± 0.00258` | `0.70713` | `0.18 s` |
| `Split Boost (ω = 0, FREE TW from [p,p])` | `0.19778 ± 0.00176` | `0.70333` | `0.35 s` |
| **`Explicit Rot3 + Boost (ω ≠ 0)`** | **`0.13159 ± 0.05266`** 🏆 | **`0.80261`** 🏆 | `0.46 s` |

**Takeaway:** Because Thomas-Wigner gyration is **second order** ($\theta_{\mathrm{TW}} \propto v_1 v_2$) and entangled with 1st-order boost translation, SGD cannot easily use it to replace explicit 1st-order $\mathrm{SO}(3)$ precession (`Rot3`, `-33.5%` MSE). This cleanly reconciles why dropping $\omega$ works well on 1D language modeling (weak 3D precession, `~30%` faster) while strongly chiral physics / 2D board dynamics still benefit from explicit precession.

---

## License

MIT
