# PC-001301: Optimal Kinematic Dynamos in Spheres and Finite Cylinders

**Result class:** Rigorous partial result (universal & aspect-ratio-dependent enstrophy lower bounds, complete forensic audit of the 16 completed HPC shards, sparse-eigenvalue follow-up benchmarks, and conjectured $\Theta(\Gamma^{-1/2})$ tall-cylinder scaling after formal withdrawal of Theorem 3 in Revision 1).

## Honest Scope

The full open problem asks for the exact minimum critical magnetic Reynolds number $\mathrm{Rm}_{\omega,\min}(\Gamma) = \inf (a^2 W/\eta)$ for smooth, steady, incompressible, no-slip velocity fields in right circular cylinders $C_{a,h}$ ($\Gamma = h/a$) with insulating exterior, optimal flows attaining it, and comparisons against laboratory driving families. We do **not** determine exact finite-$\Gamma$ optima; we prove:

1. **Theorem 1 & Corollary 1a (Improved Universal & Spherical Lower Bound):** Via a traceless rate-of-strain energy inequality, $\mathrm{Rm}_{\omega,\min}(\Omega) \ge \frac{3^{5/4}\pi}{2} \frac{a^2 \mu_1(\Omega)^{1/4}}{|\Omega|^{1/2}}$ for every bounded Lipschitz domain $\Omega$ with insulating exterior. For the sphere $B_a$, $\mathrm{Rm}_{\omega,\min}(B_a) \ge \frac{3^{7/4}\pi}{4} > 5.370961967951$, strictly improving Luo et al. (2020) ($\frac{3^{5/4}\pi}{4} \approx 3.100926$) by an exact factor of $\sqrt{3}$ and Proctor (1979) ($\sqrt{3/8} \approx 0.612372$, `doi:10.1080/03091927908244535`) by $\approx 8.77\times$.
2. **Lemma 3 & Corollary 1b (Infinite-Cylinder Eigenvalue & Tall-Cylinder Lower Bound):** We certify $a^2 \mu_1(\mathbb{R}\times D_a) \in [5.60550390, 5.6055040]$ (attained by an $m = \pm 1$, $ak \approx 0.45254$ helical mode, strictly below $j_{0,1}^2 \approx 5.78318596$, with the complete regular $\kappa = 0$ interior ansatz verified in Revision 2), yielding $\mathrm{Rm}_{\omega,\min}(C_{a,h}) > 5.383939535039\,\Gamma^{-1/2}$ for all $\Gamma > 0$.
3. **Theorem 2 (Thin-Cylinder Lower Bound):** Via anisotropic 1D-Poincaré + 2D-Ladyzhenskaya inequalities, $\mathrm{Rm}_{\omega,\min}(C_{a,h}) \ge 3\sqrt{\pi/2}\,\Gamma^{-1} > 3.759942411946\,\Gamma^{-1}$ for all $\Gamma > 0$, improving Corollary 1b for $\Gamma < \Gamma_\times \approx 0.487710$.
4. **Withdrawn Theorem 3 & Conjecture 1 (Tall-Cylinder Scaling and Vanishing Infimum):** An earlier proof of $\mathrm{Rm}_{\omega,\min}(\Gamma) \le c_2 \Gamma^{-1/2}$ for all $\Gamma \ge 2$ is **withdrawn** in Revision 1 (`issuecomment-7965013940`) because the homogenized operator $\mathcal{L}_{0,\Gamma} = -D_\Gamma - M^2 \nabla\times(\chi^2\cdot)$ is not self-adjoint whenever $\nabla(\chi^2) \not\equiv 0$ (skew-adjoint part $-\frac{M^2}{2}P_\Gamma(\nabla(\chi^2)\times\cdot)$ of exact operator norm $\frac{M^2}{2}\|\nabla(\chi^2)\|_\infty \ge 2 M^2$), invalidating four spectral/resolvent steps. The $\Theta(\Gamma^{-1/2})$ scaling and $\lim_{\Gamma\to\infty}\mathrm{Rm}_{\omega,\min}(\Gamma) = 0$ are reframed as **Conjecture 1** (numerical result / conjecture), while retaining the verified algebraic ingredients (ABC(1,1,1) identities, two-term corrector symbol, and exact rational Rayleigh quotient $\gamma_* = 207480/3197$ of the *symmetric part* $\mathcal{L}_{0,\Gamma,\mathrm{sym}}$).
5. **Forensic HPC Audit (`wave5/PC-1301`):** Exact sparse-eigenvalue auditing of all 16 completed shards proves that a floor bug in `estimate_rho_diff()` (`std::max(rc[0]*rc[0], 0.04)`) and `s <= 80` caused catastrophic RKC2 instability across **all 64 `m = 2` results** and **all 16 `convergence` tables** (reproduced to relative error $\le 9.483 \times 10^{-7}$ across all 16 `m = 2` unrestricted shards). It also identifies penalty-value outputs at $\Gamma = 0.50$, the conducting outer-wall BC mismatch (`E_tan = 0`), non-aligned interface sawtooth oscillations, and the $n_z = 4$ global-Chebyshev obstruction to axial localization. Meanwhile, `FlowBasis` (max $|W - 1| = 3.585 \times 10^{-10}$), discrete $\nabla_h\cdot(\nabla_h\times\mathbf{E}) \equiv 0$, `m = 1` thresholds for $\Gamma \in [0.75, 6.00]$ (agreeing to $0.003\%$–$0.059\%$), and staggered axis handling (`TE_1` error $0.015\%$) are confirmed accurate.
6. **Follow-Up Sparse-Eigenvalue Benchmarks:** Interface-aligned grids restore smooth monotone convergence (and reveal a $6.1\%$ outer-box effect on Task 6 as $R_{\mathrm{ext}}$ moves from $1.5$ to $2.5$: $94.7287 \to 88.9947$). Embedding the Task 6 flow inside tall cylinders $\Gamma = 2..10$ (finite conducting outer box, $\eta_{\mathrm{ext}} = 160$) numerically exhibits constant $\mathrm{Rm}_\omega\sqrt{\Gamma} \approx 129.51$, dropping to $\mathrm{Rm}_\omega \approx 40.9532$ at $\Gamma = 10$ ($36.5\%$ below the spherical optimum $64.45$), motivating Conjecture 1.

See [proof.md](proof.md) for full proofs, audit details, and primary-source references.

## Overlap Check

- `commons_contributions.json` (`354` problems, `1,575` solutions, `4` revisions, `1` review, `14` activity): **0 hits** for `PC-1301` / `PC-001301`.
- Live GitHub `OpenRSI-Foundation/physics-commons` (`state=all`, `4,678` total issues+PRs: `4,676` issues, `2` PRs; `2,409` open, `2,269` closed): **0 hits** for `PC-1301` / `PC-001301`.

## Primary Sources Verified

- A. P. Willis (2012), PRL 109, 251101, `arXiv:1209.1559` (source `.tex` verified).
- L. Chen et al. (2018), JFM 839, 1–32, `doi:10.1017/jfm.2017.924` (HAL `hal-04466160` confirmed accessible).
- D. Holdenried-Chernoff, L. Chen & A. Jackson (2019), Proc. R. Soc. A 475, 20190308, `doi:10.1098/rspa.2019.0308` (abstract verified).
- J. Luo, L. Chen, K. Li & A. Jackson (2020), Proc. R. Soc. A 476(2233), 20190675, `doi:10.1098/rspa.2019.0675`, `PMC7016542` (Sections 2–4 verified directly).
- M. R. E. Proctor (1979), *Necessary conditions for the magnetohydrodynamic dynamo*, Geophys. Astrophys. Fluid Dyn. 14(1), 127–145, `doi:10.1080/03091927908244535` (Crossref metadata verified; cited as ref. [30] in Luo et al. 2020 `PMC7016542` for the $\sqrt{3/8}$ viscous-dissipation/enstrophy bound; distinct from M. R. E. Proctor 1977, GAFD 9(1), 89–93, `doi:10.1080/03091927708242317`, Crossref verified, which strengthens Backus's maximum strain-rate criterion).

## Raw HPC Archive Inventory (`raw_hpc/` and `solve.cpp`)

| File | Bytes | SHA-256 |
|---|---:|---|
| `raw_hpc/results_0.json` | 5135 | `35068bb796e6e88092d05cc99b03221a1cf9767c1fcfb5bb0ee8bc2beaf994c1` |
| `raw_hpc/results_1.json` | 5146 | `e0da433b43fe71d1405a11afea1d06ff176cd94891f03cb3e9e9a4dbb6255650` |
| `raw_hpc/results_2.json` | 5114 | `f68853b1277b8ed0907ccef51cebd10e6a2eb501a8b42682ffb7db24290ab304` |
| `raw_hpc/results_3.json` | 5115 | `a5bd3e446d545fb0a7275ba05496c419887accc710578ab646b4ba61d62b4077` |
| `raw_hpc/results_4.json` | 5117 | `b57e4f32ee10774819fa324ffe14f9a0c2c5049cd12fe866b5b0b01f595625f8` |
| `raw_hpc/results_5.json` | 5107 | `679541f47c1a7a67704c6bc0e48714c4003c86d7bb83874c816f8f79442e57cb` |
| `raw_hpc/results_6.json` | 5102 | `99ee8fd9f4763205c7b8d2cf1bcf260798b891aafec070f9490cbb09b2fa8a7f` |
| `raw_hpc/results_7.json` | 5118 | `f3444874d164e43a4d7de3bd359ba63d13e2d6a8cdd70784234ad7fa551e9fd7` |
| `raw_hpc/results_8.json` | 5109 | `76948270971ac551040d612245be4fdbe9db01d4416c587dc68ff77e604f1d9d` |
| `raw_hpc/results_9.json` | 5113 | `b8d385b614b159cee22aa428901f83ce43a2f191252e96f3c2e38a06d3264cbf` |
| `raw_hpc/results_10.json` | 5087 | `1ac5ac02c3332de849b219391f6e9c7f3f4fdbf1b900b96eedbe715d61a1fbf6` |
| `raw_hpc/results_11.json` | 5112 | `92fc6103cfbaea0d82bab0195bcafce0ab57f33a80a7c64c24e11afc61773bc5` |
| `raw_hpc/results_12.json` | 5082 | `84d1bbc70305f1dab2dca64dac4cb4c1bf28a141d7b24cfd85b4aa4fc12f3ac8` |
| `raw_hpc/results_13.json` | 5077 | `d6b7f5e298e771bb1db56ab0a9dd4ddec4c7e5366f3ef61f853e6c7c5a340cc1` |
| `raw_hpc/results_14.json` | 5080 | `62738081e4bebcaf60c597973b13e98ab1226c9ec203349065ab0aec77680b34` |
| `raw_hpc/results_15.json` | 5064 | `dd23ab85fe7d7f0f3ff4484203ca9b4e5c90919315ee4b4f28e8746d60a8099c` |
| `raw_hpc/smoke.json` | 1227 | `b4d789997d1ce15128964a592a698a32b82f44de90107230f57f5051c3827ab6` |
| `raw_hpc/smoke.log` | 117 | `dae21b6d0913d79b80340ed1eecef6c84ab7f7d3d643944f570ef21d0ad80ba3` |
| `solve.cpp` | 48586 | `a4b53457400c5c720fae43d64a51a47a02c61037dffa0c96849387d64c230271` |

## Reproduction

```sh
sh verify.sh
```

`verify.sh` runs `verify.py` deterministically (requires Python 3 with `numpy`, `scipy`, `sympy`, `python-flint`), writes byte-exact `check_output.txt`, executes all symbolic/interval-arithmetic/SHA-256/sparse-eigenvalue/RKC2/follow-up/tamper/privacy/hygiene checks, and exits `0`.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
