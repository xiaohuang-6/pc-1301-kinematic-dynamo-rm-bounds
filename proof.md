# PC-001301: Rigorous Enstrophy Lower Bounds, Exact Asymptotic Scaling in Finite Cylinders, and Forensic Audit of the Wave-5 HPC Campaign

## Scope and Partial-Result Statement

Consider a bounded Lipschitz conducting domain $\Omega \subset \mathbb{R}^3$ of characteristic radius $a$ filled with a fluid of constant magnetic diffusivity $\eta > 0$, surrounded by an electrically insulating exterior $\mathbb{R}^3 \setminus \Omega$ of the same magnetic permeability. Admissible flows are smooth, steady, incompressible ($\nabla \cdot \mathbf{u} = 0$), no-slip ($\mathbf{u}|_{\partial\Omega} = 0$) velocity fields. Using the volume root-mean-square vorticity
$$W = \left(\frac{1}{|\Omega|} \int_\Omega |\nabla \times \mathbf{u}|^2 \, dV\right)^{1/2}, \qquad \mathrm{Rm}_\omega = \frac{a^2 W}{\eta},$$
we study $\mathrm{Rm}_{\omega,\min}(\Omega) := \inf \{\mathrm{Rm}_\omega(\mathbf{u}) : \mathbf{u} \text{ admissible and sustains a nondecaying magnetic eigenmode}\}$, focusing on finite right circular cylinders $C_{a,h} = \{r < a,\; |z| < h/2\}$ of aspect ratio $\Gamma = h/a > 0$, alongside the unit sphere $B_a$.

**Honest partial-result scope:** This package does *not* determine the exact numerical value of $\mathrm{Rm}_{\omega,\min}(\Gamma)$ at fixed finite $\Gamma$, nor the exact onset thresholds of unrestricted laboratory driving families across all $\Gamma$. Instead, it establishes:

1. **Theorem 1 (Improved Universal Enstrophy Lower Bound):** For every bounded Lipschitz domain $\Omega$ with insulating exterior, a traceless rate-of-strain energy inequality yields a universal bound in terms of the fundamental free-decay eigenvalue $\mu_1(\Omega)$. For the unit sphere $B_a$, this gives $\mathrm{Rm}_{\omega,\min}(B_a) \ge \frac{3^{7/4}\pi}{4} > 5.370961967951$, improving the published bound $\frac{3^{5/4}\pi}{4} \approx 3.1009$ of Luo, Chen, Li & Jackson (2020) by an exact factor of $\sqrt{3}$.
2. **Lemma 3 & Corollary 1b (Exact Infinite-Cylinder Free-Decay Eigenvalue and Tall-Cylinder Lower Bound):** We prove rigorously that the fundamental free-decay eigenvalue of the infinite conducting cylinder $\mathbb{R} \times D_a$ with insulating exterior satisfies $a^2 \mu_1(\mathbb{R} \times D_a) \in [5.60550390, 5.6055040]$ (attained by an $m = 1$, $k \approx 0.45254/a$ helical dipole mode, strictly below the axisymmetric/2D value $j_{0,1}^2 \approx 5.78318596$), yielding $\mathrm{Rm}_{\omega,\min}(C_{a,h}) > 5.383939535039 \, \Gamma^{-1/2}$ for all $\Gamma > 0$.
3. **Theorem 2 (Thin-Cylinder $\Gamma^{-1}$ Lower Bound):** An anisotropic 1D-Poincaré / 2D-Ladyzhenskaya estimate yields $\mathrm{Rm}_{\omega,\min}(C_{a,h}) \ge 3\sqrt{\pi/2}\,\Gamma^{-1} > 3.759942411946 \, \Gamma^{-1}$ for all $\Gamma > 0$, strictly dominating Corollary 1b for $\Gamma < \Gamma_\times \approx 0.487710$.
4. **Theorem 3 (Two-Sided $\Theta(\Gamma^{-1/2})$ Asymptotics and Vanishing Infimum):** Using a smooth, compactly supported, two-scale helical Beltrami (ABC) flow inside $B_{1/2} \Subset C_{1,\Gamma}$ and a rigorous Schur-complement homogenization proof with explicit two-term divergence-free corrector, we prove that there exists a finite constant $c_2 > 0$ independent of $\Gamma$ such that $\mathrm{Rm}_{\omega,\min}(\Gamma) \le c_2 \Gamma^{-1/2}$ for all $\Gamma \ge 2$. Combined with Corollary 1b, $\mathrm{Rm}_{\omega,\min}(\Gamma) = \Theta(\Gamma^{-1/2})$ as $\Gamma \to \infty$, and in particular $\lim_{\Gamma\to\infty}\mathrm{Rm}_{\omega,\min}(\Gamma) = 0$.
5. **Forensic Audit of the 16 Completed HPC Shards (`wave5/PC-1301`) & Follow-Up Benchmarks:** Independent exact sparse-eigenvalue verification proves that a floor bug in `estimate_rho_diff()` caused catastrophic RKC2 blowup that corrupted all 64 `m = 2` results and all 16 `convergence` tables (reproduced to relative error $\le 9.483 \times 10^{-7}$ across all 16 shards), identifies the penalty-value reporting at $\Gamma = 0.50$, the conducting outer-wall boundary condition mismatch, the non-aligned interface sawtooth, and the $n_z = 4$ axial localization obstruction. Follow-up sparse-eigenvalue studies confirm smooth interface-aligned convergence and explicitly demonstrate a localized flow achieving $\mathrm{Rm}_\omega \approx 40.9533$ at $\Gamma = 10$ (36% below the spherical optimum $64.45$, with $\mathrm{Rm}_\omega \sqrt{\Gamma} \approx 129.51$).

---

## 1. Formulation and Foundational Identities

Let $\Omega \subset \mathbb{R}^3$ be a bounded Lipschitz domain (in particular $\Omega = B_a$ or $\Omega = C_{a,h}$). Define the closed solenoidal magnetic Hilbert space
$$\mathcal{H}_\Omega := \big\{\mathbf{B} \in L^2(\mathbb{R}^3)^3 : \nabla \cdot \mathbf{B} = 0 \text{ on } \mathbb{R}^3,\; \nabla \times \mathbf{B} = 0 \text{ on } \mathbb{R}^3 \setminus \Omega\big\},$$
with form domain $\mathcal{V}_\Omega := \mathcal{H}_\Omega \cap H^1(\mathbb{R}^3)^3$. Notice that membership in $H^1(\mathbb{R}^3)^3$ encodes continuity of all three components of $\mathbf{B}$ across $\partial\Omega$ (equal permeability everywhere, no surface current). On $\mathbb{R}^3 \setminus \Omega$, $\nabla \times \mathbf{B} = 0$ and $\nabla \cdot \mathbf{B} = 0$ imply $\mathbf{B} = -\nabla \Phi$ with $\Delta \Phi = 0$; since $\int_{\partial B_R} \mathbf{B} \cdot \mathbf{n}\,dS = 0$, the monopole term vanishes and $\Phi = O(|\mathbf{x}|^{-2})$, $\mathbf{B} = O(|\mathbf{x}|^{-3})$.

Let $D_\Omega$ be the nonnegative self-adjoint Friedrichs/Kato operator on $\mathcal{H}_\Omega$ associated with the closed quadratic form
$$\mathcal{Q}_\Omega(\mathbf{B}) := \int_\Omega |\nabla \times \mathbf{B}|^2 \, dV, \qquad \mathbf{B} \in \mathcal{V}_\Omega.$$
Its fundamental free-decay eigenvalue is
$$\mu_1(\Omega) := \inf_{\mathbf{B} \in \mathcal{V}_\Omega \setminus \{0\}} \frac{\int_\Omega |\nabla \times \mathbf{B}|^2 \, dV}{\int_{\mathbb{R}^3} |\mathbf{B}|^2 \, dV}.$$
Under non-dimensionalization by length $a$, time $a^2/\eta$, and velocity $a W$, the normalized flow satisfies $|\Omega|^{-1} \int_\Omega |\nabla \times \mathbf{u}|^2 \, dV = 1$, and the kinematic induction equation reads
$$\partial_t \mathbf{B} = \mathrm{Rm}_\omega \nabla \times (\mathbf{u} \times \mathbf{B}) - D_\Omega \mathbf{B}.$$

**Lemma 1 (No-Slip Enstrophy–Strain Identities).** For any smooth, incompressible ($\nabla\cdot\mathbf{u} = 0$), no-slip ($\mathbf{u}|_{\partial\Omega} = 0$) vector field $\mathbf{u}$ on a bounded Lipschitz domain $\Omega$ with symmetric rate-of-strain tensor $S_{ij} = \frac{1}{2}(\partial_i u_j + \partial_j u_i)$ and largest eigenvalue $\lambda_{\max}(\mathbf{S})$:
1. $\int_\Omega |\nabla \mathbf{u}|^2 \, dV = \int_\Omega |\nabla \times \mathbf{u}|^2 \, dV = |\Omega| W^2$.
2. $\int_\Omega S_{ij} S_{ij} \, dV = \frac{1}{2} \int_\Omega |\nabla \mathbf{u}|^2 \, dV = \frac{1}{2} |\Omega| W^2$.
3. Pointwise, $\max\big(0, \lambda_{\max}(\mathbf{S})\big)^2 \le \frac{2}{3} S_{ij} S_{ij}$.
4. Consequently, $\left\|\max(0, \lambda_{\max}(\mathbf{S}))\right\|_{L^2(\Omega)} \le \frac{1}{\sqrt{3}} |\Omega|^{1/2} W$.

*Proof.* Extending $\mathbf{u}$ by $0$ to $\mathbb{R}^3$ places $\mathbf{u} \in H^1(\mathbb{R}^3)^3$ with $\nabla \cdot \mathbf{u} = 0$ weakly on $\mathbb{R}^3$. By Plancherel, $|\boldsymbol{\xi} \times \hat{\mathbf{u}}|^2 + |\boldsymbol{\xi} \cdot \hat{\mathbf{u}}|^2 = |\boldsymbol{\xi}|^2 |\hat{\mathbf{u}}|^2$, so (1) holds immediately without requiring boundary smoothness. Similarly, $\int_{\mathbb{R}^3} \partial_i u_j \partial_j u_i \, dV = \int_{\mathbb{R}^3} (i\xi_i \hat u_j)(i\xi_j \hat u_i)^* \, d\boldsymbol{\xi} = \int_{\mathbb{R}^3} |\boldsymbol{\xi} \cdot \hat{\mathbf{u}}|^2 \, d\boldsymbol{\xi} = 0$, whence
$$\int_\Omega S_{ij} S_{ij} \, dV = \frac{1}{2}\int_\Omega \big(|\nabla \mathbf{u}|^2 + \partial_i u_j \partial_j u_i\big)\,dV = \frac{1}{2}|\Omega| W^2,$$
proving (2). For (3), let $\lambda_1, \lambda_2, \lambda_3 \in \mathbb{R}$ be the eigenvalues of $\mathbf{S}$; since $\operatorname{tr}(\mathbf{S}) = \nabla\cdot\mathbf{u} = 0$, we have $\lambda_3 = -\lambda_1 - \lambda_2$, and
$$\frac{2}{3}(\lambda_1^2 + \lambda_2^2 + \lambda_3^2) - \lambda_1^2 = \frac{1}{3}(\lambda_1 + 2\lambda_2)^2 \ge 0.$$
Thus $\lambda_1^2 \le \frac{2}{3} S_{ij} S_{ij}$ for every eigenvalue $\lambda_1$, proving (3). Integrating (3) and substituting (2) gives (4). $\square$

**Lemma 2 (Plancherel Identity and Domain Monotonicity for $\mu_1$).**
1. For every $\mathbf{B} \in \mathcal{V}_\Omega$,
$$\int_{\mathbb{R}^3} |\nabla \mathbf{B}|^2 \, dV = \int_{\mathbb{R}^3} |\nabla \times \mathbf{B}|^2 \, dV = \int_\Omega |\nabla \times \mathbf{B}|^2 \, dV.$$
2. If $\Omega_1 \subset \Omega_2$ are domains in $\mathbb{R}^3$ (bounded or unbounded), then $\mathcal{V}_{\Omega_1} \subset \mathcal{V}_{\Omega_2}$ and $\mu_1(\Omega_1) \ge \mu_1(\Omega_2)$.

*Proof.* (1) follows directly from Plancherel since $\nabla \cdot \mathbf{B} = 0$ weakly on $\mathbb{R}^3$ and $\nabla \times \mathbf{B} = 0$ on $\mathbb{R}^3 \setminus \Omega$. (2) follows because any $\mathbf{B} \in \mathcal{V}_{\Omega_1}$ satisfies $\nabla \times \mathbf{B} = 0$ on $\mathbb{R}^3 \setminus \Omega_1 \supset \mathbb{R}^3 \setminus \Omega_2$, with $\int_{\Omega_2} |\nabla\times\mathbf{B}|^2 = \int_{\Omega_1} |\nabla\times\mathbf{B}|^2$. $\square$

---

## 2. Theorem 1: Improved Universal Lower Bound via Traceless Strain

We recall the sharp Aubin–Talenti Sobolev inequality on $\mathbb{R}^3$ (Aubin 1976; Talenti 1976; also quoted in Luo et al. 2020, Eq. (4.5)): for every scalar $f \in \dot H^1(\mathbb{R}^3)$,
$$\|f\|_{L^6(\mathbb{R}^3)} \le C_{\mathrm{AT}} \|\nabla f\|_{L^2(\mathbb{R}^3)}, \qquad C_{\mathrm{AT}} := 3^{-1/2} \left(\frac{2}{\pi}\right)^{2/3}.$$
By the diamagnetic (Kato) inequality $|\nabla |\mathbf{B}|| \le |\nabla \mathbf{B}|$ a.e. (verified by differentiating $g_\delta = (|\mathbf{B}|^2 + \delta^2)^{1/2}$ and letting $\delta \to 0^+$), every $\mathbf{B} \in \mathcal{V}_\Omega$ satisfies
$$\|\mathbf{B}\|_{L^6(\Omega)} \le \|\mathbf{B}\|_{L^6(\mathbb{R}^3)} \le C_{\mathrm{AT}} \|\nabla \mathbf{B}\|_{L^2(\mathbb{R}^3)} = C_{\mathrm{AT}} \|\nabla \times \mathbf{B}\|_{L^2(\Omega)}.$$

**Theorem 1.** *Let $\Omega \subset \mathbb{R}^3$ be a bounded Lipschitz domain with characteristic radius $a$ and insulating exterior. For every smooth, steady, incompressible, no-slip flow $\mathbf{u}$ on $\Omega$ admitting a nondecaying magnetic eigenmode $\mathbf{B} \in \mathcal{V}_\Omega \setminus \{0\}$ with $\operatorname{Re}(\lambda) \ge 0$ (possibly complex/oscillatory),*
$$\mathrm{Rm}_\omega = \frac{a^2 W}{\eta} \ge \sqrt{3}\, C_{\mathrm{AT}}^{-3/2} \frac{a^2 \mu_1(\Omega)^{1/4}}{|\Omega|^{1/2}} = \frac{3^{5/4}\pi}{2} \frac{a^2 \mu_1(\Omega)^{1/4}}{|\Omega|^{1/2}}.$$

*Proof.* Taking the real part of the $L^2(\mathbb{R}^3)$ inner product of $\lambda \mathbf{B} = \nabla \times (\mathbf{u} \times \mathbf{B}) - \eta D_\Omega \mathbf{B}$ with $\mathbf{B}$ (with dimensional $\mathbf{u}$, normalized to $|\Omega|^{-1}\int_\Omega |\nabla\times\mathbf{u}|^2 = W^2$) yields
$$0 \le \operatorname{Re}(\lambda) \|\mathbf{B}\|_{L^2(\mathbb{R}^3)}^2 = \operatorname{Re} \int_\Omega \overline{\mathbf{B}} \cdot \nabla \times (\mathbf{u} \times \mathbf{B})\,dV - \eta \int_\Omega |\nabla \times \mathbf{B}|^2\,dV.$$
Since $\nabla\cdot\mathbf{u} = \nabla\cdot\mathbf{B} = 0$ and $\mathbf{u}|_{\partial\Omega} = 0$, we have $\nabla\times(\mathbf{u}\times\mathbf{B}) = (\mathbf{B}\cdot\nabla)\mathbf{u} - (\mathbf{u}\cdot\nabla)\mathbf{B}$, and $\operatorname{Re}\int_\Omega \overline{\mathbf{B}}\cdot(\mathbf{u}\cdot\nabla)\mathbf{B}\,dV = \frac{1}{2}\int_\Omega \mathbf{u}\cdot\nabla(|\mathbf{B}|^2)\,dV = 0$. Writing $\mathbf{B} = \mathbf{B}_r + i\mathbf{B}_i$ (with $\mathbf{B}_r, \mathbf{B}_i$ real) and using symmetry of $\mathbf{S}$,
$$\operatorname{Re}\int_\Omega \overline{\mathbf{B}}\cdot(\mathbf{B}\cdot\nabla)\mathbf{u}\,dV = \int_\Omega (\mathbf{B}_r\cdot\mathbf{S}\mathbf{B}_r + \mathbf{B}_i\cdot\mathbf{S}\mathbf{B}_i)\,dV \le \int_\Omega \max\big(0,\lambda_{\max}(\mathbf{S})\big) |\mathbf{B}|^2\,dV.$$
By Cauchy–Schwarz and Lemma 1(4),
$$\int_\Omega \max\big(0,\lambda_{\max}(\mathbf{S})\big) |\mathbf{B}|^2\,dV \le \frac{|\Omega|^{1/2} W}{\sqrt{3}} \|\mathbf{B}\|_{L^4(\Omega)}^2.$$
By Cauchy–Schwarz again, $\|\mathbf{B}\|_{L^4(\Omega)}^4 = \int_\Omega |\mathbf{B}| \cdot |\mathbf{B}|^3\,dV \le \|\mathbf{B}\|_{L^2(\Omega)} \|\mathbf{B}\|_{L^6(\Omega)}^3$, so
$$\|\mathbf{B}\|_{L^4(\Omega)}^2 \le \|\mathbf{B}\|_{L^2(\Omega)}^{1/2} \|\mathbf{B}\|_{L^6(\Omega)}^{3/2} \le \mu_1(\Omega)^{-1/4} C_{\mathrm{AT}}^{3/2} \|\nabla \times \mathbf{B}\|_{L^2(\Omega)}^2,$$
using $\|\mathbf{B}\|_{L^2(\Omega)} \le \|\mathbf{B}\|_{L^2(\mathbb{R}^3)} \le \mu_1(\Omega)^{-1/2} \|\nabla\times\mathbf{B}\|_{L^2(\Omega)}$ and Lemma 2(1). Since $\mathbf{B} \neq 0$, $\|\nabla\times\mathbf{B}\|_{L^2(\Omega)} > 0$ (otherwise $\mu_1(\Omega) > 0$ forces $\mathbf{B} = 0$). Dividing by $\|\nabla\times\mathbf{B}\|_{L^2(\Omega)}^2$ gives
$$\eta \le \frac{|\Omega|^{1/2} W}{\sqrt{3}} \mu_1(\Omega)^{-1/4} C_{\mathrm{AT}}^{3/2}.$$
Substituting $C_{\mathrm{AT}}^{-3/2} = 3^{3/4} (\pi/2)$ yields $\sqrt{3}\, C_{\mathrm{AT}}^{-3/2} = \frac{3^{5/4}\pi}{2}$ and completes the proof. $\square$

**Corollary 1a (Unit Sphere $B_a$).** *For a sphere of radius $a$ with insulating exterior,*
$$\mathrm{Rm}_{\omega,\min}(B_a) \ge \frac{3^{7/4}\pi}{4} > 5.370961967951.$$

*Proof.* By spherical-harmonic poloidal–toroidal decomposition of the free-decay eigenproblem $\nabla\times\nabla\times\mathbf{B} = \mu \mathbf{B}$ in $B_1$ matched to $\mathbf{B} = -\nabla(c r^{-\ell-1} Y_\ell^m)$ on $r > 1$ ($\ell \ge 1$), toroidal modes satisfy $j_\ell(k) = 0$ ($k \ge j_{1,1}^{\mathrm{sph}} > 4.49 > \pi$), while poloidal modes satisfy $k j_\ell'(k) + (\ell+1) j_\ell(k) = k j_{\ell-1}(k) = 0$, whose smallest positive zero across all $\ell \ge 1$ is $j_{0,1}^{\mathrm{sph}} = \pi$ (Backus 1958). By scaling, $\mu_1(B_a) = \pi^2 / a^2$. Substituting $|\Omega| = \frac{4\pi}{3} a^3$ into Theorem 1 gives
$$\frac{3^{5/4}\pi}{2} \cdot \frac{\pi^{1/2}}{(4\pi/3)^{1/2}} = \frac{3^{5/4}\pi}{2} \cdot \frac{3^{1/2}}{2} = \frac{3^{7/4}\pi}{4}.$$
Certified 50-digit interval arithmetic (`flint`/`arb`, downward rounding) confirms $\frac{3^{7/4}\pi}{4} > 5.370961967951$. $\square$

*Remark.* Luo, Chen, Li & Jackson (2020), Eq. (4.11) (verified directly from `PMC7016542`), obtain $\mathrm{Rm}_\omega \ge \frac{3^{5/4}\pi}{4} \approx 3.100926$ on $B_1$. Corollary 1a improves this by an exact factor of $\sqrt{3} \approx 1.732051$, and improves Proctor's (1977) bound $\sqrt{3/8} \approx 0.612372$ by a factor of $\frac{3^{5/4}\pi}{2^{1/2}} \approx 8.770744$. (Note also the distinction between magnetic boundary conditions: Chen et al. 2018 find $\mathrm{Rm}_{c,\min} \approx 64.45$ for an insulating exterior, whereas Luo et al. 2020 find $62.06$ no-slip and $57.07$ free-slip for pseudo-vacuum/perfectly conducting magnetic boundaries.)

### Exact Free-Decay Eigenvalue of the Infinite Cylinder

**Lemma 3.** *For the infinite conducting cylinder $\mathbb{R} \times D_a$ of radius $a$ with insulating exterior, the fundamental free-decay eigenvalue satisfies*
$$a^2 \mu_1(\mathbb{R} \times D_a) \in [5.60550390,\; 5.6055040],$$
*strictly below $j_{0,1}^2 \approx 5.78318596$ (attained by a helical $m = \pm 1$ mode near $a k \approx 0.45254$).*

*Proof.* Set $a = 1$ by scaling. Since the domain is invariant under rotations in $\phi$ and translations in $z$, Plancherel in $z$ and Fourier series in $\phi$ decompose $\mathcal{Q}_{\mathbb{R}\times D_1}(\mathbf{B}) / \|\mathbf{B}\|_{L^2(\mathbb{R}^3)}^2$ into independent radial problems labeled by $(m, k) \in \mathbb{Z} \times \mathbb{R}$. By symmetry $m \mapsto -m$ and $k \mapsto -k$, take $m \ge 0$ and $k \ge 0$. Set $\mu_{\mathrm{lb}} := 5.6055039$ and note $j_{0,1} \in [2.4048255576957727, 2.4048255576957728]$, so $\sqrt{\mu_{\mathrm{lb}}} < 2.3676 < j_{0,1}$.

For any eigenmode with $\mu = \kappa^2 + k^2 \ge 0$, write the interior field as $\mathbf{B}_{\mathrm{in}} = \alpha \nabla\times(\psi_T \hat{\mathbf{z}}) + \beta \nabla\times\nabla\times(\psi_P \hat{\mathbf{z}})$ with $\psi_T = \psi_P = J_m(\kappa r) e^{im\phi+ikz}$ and the exterior field ($k > 0$) as $\mathbf{B}_{\mathrm{ext}} = -\nabla(\gamma K_m(kr) e^{im\phi+ikz})$. Continuity of $(B_r, B_\phi, B_z)$ at $r = 1$ (which automatically enforces $J_r(1) = 0$) gives the homogeneous $3 \times 3$ system (setting $\tilde\gamma = i\gamma$):
$$\begin{pmatrix} 0 & \kappa^2 J_m(\kappa) & k K_m(k) \\ m J_m(\kappa) & k \kappa J_m'(\kappa) & -k K_m'(k) \\ -\kappa J_m'(\kappa) & -mk J_m(\kappa) & m K_m(k) \end{pmatrix} \begin{pmatrix} \alpha \\ \beta \\ \tilde\gamma \end{pmatrix} = 0.$$
Notice also $k \ge \sqrt{\mu_{\mathrm{lb}}}$ immediately gives $\mu = \kappa^2 + k^2 \ge k^2 \ge \mu_{\mathrm{lb}}$ whenever $\kappa$ is real, and we rule out imaginary $\kappa = iq$ ($0 < q \le k$) for all $k > 0$ below.

- **Case $k = 0$:** The axial component decouples with $B_z(1) = 0$ ($\mu \ge j_{m,1}^2$ for $m \ge 1$, and $B_z = 0$ for $m = 0$ since constant fields are not in $L^2(\mathbb{R}^2)$). The horizontal field has $\mathbf{B}_h = \nabla_h \times (\psi \hat{\mathbf{z}})$ with $\psi = J_m(\kappa r) e^{im\phi}$ on $r < 1$ and $c r^{-m} e^{im\phi}$ on $r > 1$ ($m \ge 1$), giving $\kappa J_m'(\kappa) + m J_m(\kappa) = \kappa J_{m-1}(\kappa) = 0$, hence $\mu = \kappa^2 \ge j_{m-1,1}^2 \ge j_{0,1}^2 > \mu_{\mathrm{lb}}$. For $m = 0, k = 0$, $B_\phi(1) = 0$ (since $c/r \notin L^2(\mathbb{R}^2)$), giving $\mu \ge j_{1,1}^2 > j_{0,1}^2 > \mu_{\mathrm{lb}}$.

- **Case $m = 0, k > 0$:** Toroidal modes satisfy $J_1(\kappa) = 0$, so $\mu \ge j_{1,1}^2 > \mu_{\mathrm{lb}}$. Poloidal modes satisfy $\kappa J_0(\kappa) K_1(k) + k J_1(\kappa) K_0(k) = 0$ (using $J_0' = -J_1$, $K_0' = -K_1$). For $\kappa \in (0, j_{0,1}]$, $J_0(\kappa) \ge 0$, $J_1(\kappa) > 0$, $K_0(k) > 0$, and $K_1(k) > 0$, so the LHS is strictly positive. For $\kappa = iq$ ($q > 0$), $q I_0(q) K_1(k) + k I_1(q) K_0(k) > 0$. For $\kappa = 0$, the poloidal potential $\psi_P = b + d r^2/4$ gives $B_r = i k d r / 2$ and $B_z = -d$; matching at $r = 1$ to $\mathbf{B}_{\mathrm{ext}} = (\gamma k K_1(k), 0, -i k \gamma K_0(k))$ yields $\gamma = i d/(2 K_1(k))$ and $d\big(1 + \frac{k K_0(k)}{2 K_1(k)}\big) = 0$, forcing $d = 0$ and $\mathbf{B} = 0$. Hence $\mu > j_{0,1}^2 > \mu_{\mathrm{lb}}$ for all $m = 0$.

- **Cases $m \ge 1, k > 0$:** Using the Bessel recurrences $\kappa J_m'(\kappa) = (u - m) J_m(\kappa)$ and $-k K_m'(k)/K_m(k) = m + w$, where
  $$u := \frac{\kappa J_{m-1}(\kappa)}{J_m(\kappa)}, \qquad w := \frac{k K_{m-1}(k)}{K_m(k)} > 0,$$
  dividing the third column by $K_m(k)$ and expanding the determinant yields $J_m(\kappa)^2 Q_m(u) = 0$ with
  $$Q_m(u) := k^2 u^2 - \big(\kappa^2(m + w) + 2 m k^2\big) u + m \kappa^2 w.$$
  Evaluating this convex quadratic at $u = 0, m, 2m$ gives the exact identities:
  $$Q_m(0) = m \kappa^2 w > 0, \qquad Q_m(m) = -m^2(\kappa^2 + k^2) < 0, \qquad Q_m(2m) = -m\kappa^2(2m + w) < 0.$$
  Hence $Q_m(u) < 0$ identically for all $u \in [m, 2m]$ (for all $m \ge 1, \kappa > 0, k > 0, w > 0$).

  1. *Imaginary $\kappa = iq$ ($q > 0$):* Here $u = q I_{m-1}(q)/I_m(q) = 2m + q I_{m+1}(q)/I_m(q) =: 2m + t$ with $t > 0$ (by $I_{m-1}(q) - I_{m+1}(q) = (2m/q)I_m(q)$). Direct expansion gives
     $$Q_m(2m + t) = k^2(2mt + t^2) + m^2 q^2 + m q^2(m + t) + m q^2 w + q^2 t w > 0,$$
     excluding all imaginary $\kappa$ for every $m \ge 1, k > 0$.
  2. *$\kappa = 0$ ($\mu = k^2$):* Testing the Jordan basis $\psi_T = a r^m$, $\psi_P = b r^m + d r^{m+2}/(4(m+1))$ yields $\nabla\times\nabla\times\mathbf{B} - k^2\mathbf{B} = (-i m d k r^{m-1}, m d k r^{m-1}, 0)$ (where $J_r = i m k(a + kb)r^{m-1} - i m d r^{m-1} + \frac{i m d k^2}{4(m+1)}r^{m+1}$; verified symbolically for $m = 1, 2, 3$ in `verify.py`), forcing $d = 0$, hence $B_z = 0$, $\tilde\gamma = 0$, and $\mathbf{B} = 0$.
  3. *Real $\kappa > 0$, $m \ge 2$, $\kappa^2 + k^2 \le \mu_{\mathrm{lb}}$:* Then $\kappa \le \sqrt{\mu_{\mathrm{lb}}} < 2.37$. For any $m \ge 1$, the first positive zero $j'_{m,1}$ of $J_m'$ satisfies $j'_{m,1} > m$: if $x_0 = j'_{m,1} \le m$, then $J_m > 0$ and $J_m' > 0$ on $(0, x_0)$ imply $J_m''(x_0) \le 0$, contradicting Bessel's equation $x_0^2 J_m''(x_0) = (m^2 - x_0^2) J_m(x_0) > 0$ for $x_0 < m$, and for $x_0 = m$ differentiating Bessel's equation gives $m^2 J_m'''(m) = -2m J_m(m) < 0$, contradicting $J_m' > 0$ on $(0, m)$. Thus for all $m \ge 3$, $j'_{m,1} > m \ge 3 > 2.37$; for $m = 2$, `arb` interval verification confirms $J_2'(x) > 0$ on $[2, 2.37]$, so $j'_{2,1} > 2.37$ as well. Since also $j'_{m+1,1} > m + 1 \ge 3 > 2.37$, we have $J_m(\kappa) > 0$, $J_m'(\kappa) > 0$, and $J_{m+1}(\kappa) > 0$ for all $\kappa \in (0, 2.37]$ and all $m \ge 2$. Therefore $u_m(\kappa) = m + \kappa J_m'(\kappa)/J_m(\kappa) = 2m - \kappa J_{m+1}(\kappa)/J_m(\kappa) \in (m, 2m)$, and hence $Q_m(u_m(\kappa)) < 0$ identically.
  4. *Real $\kappa > 0$, $m = 1$, $\kappa^2 + k^2 \le \mu_{\mathrm{lb}}$:* On $(0, j_{0,1})$, $J_0(\kappa) > 0$ and $J_1(\kappa) > 0$, and $u_1(\kappa) = \kappa J_0(\kappa)/J_1(\kappa)$ satisfies the Riccati ODE $u_1' = -(\kappa^2 + u_1^2 - 2u_1)/\kappa$. At any critical point where $u_1' = 0$, differentiating gives $u_1'' = -2 < 0$; since $u_1(0^+) = 2$, $u_1'(0^+) = 0$, and $u_1''(0^+) = -1/2 < 0$, it follows that $u_1'(\kappa) < 0$ strictly on $(0, j_{0,1})$, and hence $u_1(\kappa) \in (0, 2)$.
     - For $\kappa \in (0, 1]$, alternating Bessel series give $J_0(\kappa) \ge 1 - \kappa^2/4$ and $J_1(\kappa) \le \kappa/2$, so $u_1(\kappa) \ge 2 - \kappa^2/2 \ge 3/2 \in [1, 2]$, whence $Q_1(u_1(\kappa)) < 0$.
     - For $k \in (0, \sqrt{\mu_{\mathrm{lb}} - 1}]$ and $\kappa \in (1, \sqrt{\mu_{\mathrm{lb}} - k^2}]$, $Q_1(u)$ has exactly one root $u_-(k, \kappa) \in (0, 1)$ and one root $u_+(k, \kappa) > 2 > u_1(\kappa)$ (since $Q_1(0) > 0$, $Q_1(1) = -(\kappa^2 + k^2) < 0$, $Q_1(2) = -\kappa^2(2 + w) < 0$). The equation $Q_1(u_-) = 0$ rewrites as
       $$\frac{u_-}{1 - u_-}\left(1 + \frac{k^2}{\kappa^2}(2 - u_-)\right) = w(k).$$
       Since the left-hand side is strictly increasing in $u_- \in (0, 1)$ (note $\frac{u}{1-u}(2-u) = u + \frac{u}{1-u}$) and strictly decreasing in $\kappa$, the root $u_-(k, \kappa)$ is strictly increasing in $\kappa$. Because $u_1(\kappa)$ is strictly decreasing in $\kappa$, if $u_1(\kappa_0) > u_-(k, \kappa_0)$ at $\kappa_0 = \sqrt{\mu_{\mathrm{lb}} - k^2}$ (equivalently $Q_1(u_1(\kappa_0)) < 0$ or $u_1(\kappa_0) \ge 1$), then no root exists for any $\kappa \in (0, \kappa_0]$.
     - Centered-form 50-digit `flint`/`arb` interval arithmetic certifies this condition across all $k \in [0, \sqrt{\mu_{\mathrm{lb}} - 1}]$ in 89 boxes (using $w(k) = k K_0(k)/K_1(k) < k$ for the leftmost box containing $k = 0$, since $K_0(k) = \int_0^\infty e^{-k\cosh t}dt < \int_0^\infty \cosh t\, e^{-k\cosh t}dt = K_1(k)$).
     - Finally, at $k = 0.45254$ and $\mu_{\mathrm{ub}} = 5.6055040$, `arb` certifies $J_0(\kappa) > 0$, $J_1(\kappa) > 0$, and $Q_1(u_1(\sqrt{\mu_{\mathrm{ub}} - k^2})) > 2.68 \times 10^{-7} > 0$, while at $k = 0.45254$ and $\mu_{\mathrm{lb}} = 5.6055039$, $J_0(\kappa) > 0$, $J_1(\kappa) > 0$, and $Q_1 < 0$. By the intermediate value theorem, a genuine root exists in $(\mu_{\mathrm{lb}}, \mu_{\mathrm{ub}})$, establishing $\mu_1(\mathbb{R}\times D_1) \in [5.60550390, 5.6055040]$. $\square$

**Corollary 1b (All Finite Cylinders $C_{a,h}$).** *For every finite right circular cylinder $C_{a,h}$ of aspect ratio $\Gamma = h/a > 0$ with insulating exterior,*
$$\mathrm{Rm}_{\omega,\min}(C_{a,h}) \ge \frac{3^{5/4}\sqrt{\pi}}{2}\,\mu_1(\mathbb{R}\times D_1)^{1/4}\,\Gamma^{-1/2} > 5.383939535039\,\Gamma^{-1/2}.$$

*Proof.* Since $C_{a,h} \subset \mathbb{R} \times D_a$, Lemma 2(2) and Lemma 3 give $\mu_1(C_{a,h}) \ge \mu_1(\mathbb{R}\times D_a) \ge 5.6055039/a^2$. Substituting $|C_{a,h}| = \pi a^3 \Gamma$ into Theorem 1 yields
$$\mathrm{Rm}_{\omega,\min}(C_{a,h}) \ge \frac{3^{5/4}\pi}{2} \frac{(5.6055039)^{1/4}}{(\pi\Gamma)^{1/2}} = \frac{3^{5/4}\sqrt{\pi}}{2}\,(5.6055039)^{1/4}\,\Gamma^{-1/2}.$$
Outward-rounded 50-digit `arb` evaluation certifies this coefficient exceeds $5.383939535039$. $\square$

---

## 3. Theorem 2: Thin-Cylinder $\Gamma^{-1}$ Lower Bound

**Theorem 2.** *For every finite right circular cylinder $C_{a,h}$ of aspect ratio $\Gamma = h/a > 0$ with insulating exterior,*
$$\mathrm{Rm}_{\omega,\min}(C_{a,h}) \ge 3\sqrt{\frac{\pi}{2}}\,\Gamma^{-1} > 3.759942411946\,\Gamma^{-1}.$$
*This bound strictly improves Corollary 1b for all $\Gamma < \Gamma_\times = \frac{2}{\sqrt{3 \cdot 5.6055039}} \approx 0.487710$.*

*Proof.* From $\operatorname{Re}\langle \mathbf{B}, \nabla\times(\mathbf{u}\times\mathbf{B})\rangle = \operatorname{Re}\langle \nabla\times\mathbf{B}, \mathbf{u}\times\mathbf{B}\rangle$ (using $\mathbf{u}|_{\partial C_{a,h}} = 0$), Hölder's inequality with $(2, 3, 6)$, the Aubin–Talenti bound $\|\mathbf{B}\|_{L^6(C_{a,h})} \le C_{\mathrm{AT}} \|\nabla\times\mathbf{B}\|_{L^2(C_{a,h})}$, and nondecay ($\operatorname{Re}\lambda \ge 0$) yield
$$\eta \le C_{\mathrm{AT}} \|\mathbf{u}\|_{L^3(C_{a,h})}.$$
Let $g := |\mathbf{u}| \in H_0^1(C_{a,h})$, which satisfies $|\partial_x g| \le |\partial_x \mathbf{u}|$, $|\partial_y g| \le |\partial_y \mathbf{u}|$, and $|\partial_z g| \le |\partial_z \mathbf{u}|$ a.e. We bound $\|g\|_{L^3(C_{a,h})}^3$ using three elementary inequalities:
1. *2D Ladyzhenskaya:* For any $z \in (-h/2, h/2)$ and $(x, y) \in D_a$ (extending $g(\cdot, z)$ by $0$ outside $D_a$), $g(x,y,z)^2 = \int_{-\infty}^x 2 g \partial_x g = -\int_x^\infty 2 g \partial_x g$, so $g(x,y,z)^2 \le \int_{-\infty}^\infty |g||\partial_x g|\,dx'$ and similarly in $y$. Multiplying and integrating over $\mathbb{R}^2$ gives
   $$\|g(\cdot,z)\|_{L^4(D_a)}^4 \le \left(\int |g||\partial_x g|\,dA\right)\left(\int |g||\partial_y g|\,dA\right) \le \|g(\cdot,z)\|_2^2 \|\partial_x g(\cdot,z)\|_2 \|\partial_y g(\cdot,z)\|_2 \le \frac{1}{2}\|g(\cdot,z)\|_2^2 \|\nabla_h g(\cdot,z)\|_2^2.$$
2. *1D slice bound:* For each $(x, y) \in D_a$ and $z \in (-h/2, h/2)$, since $g(x, y, \pm h/2) = 0$, Cauchy–Schwarz on $[-h/2, z]$ and $[z, h/2]$ gives $g(z)^2 \le (z + h/2)\int_{-h/2}^z g_z^2$ and $g(z)^2 \le (h/2 - z)\int_z^{h/2} g_z^2$. Dividing by $(z + h/2)$ and $(h/2 - z)$ and adding yields $g(z)^2 \le \frac{h^2/4 - z^2}{h} \int_{-h/2}^{h/2} g_z^2 \le \frac{h}{4} \int_{-h/2}^{h/2} g_z^2$. Integrating over $D_a$ yields $\sup_{|z|\le h/2}\|g(\cdot,z)\|_2 \le \frac{h^{1/2}}{2} \|\partial_z g\|_{L^2(C_{a,h})}$.
3. *1D Poincaré:* Since $g(x, y, \pm h/2) = 0$, $\|g\|_{L^2(C_{a,h})} \le \frac{h}{\pi} \|\partial_z g\|_{L^2(C_{a,h})}$.

Combining Hölder in $(x, y)$ with (1)–(3) and Cauchy–Schwarz in $z$:
$$\begin{aligned}
\|g\|_{L^3(C_{a,h})}^3
&\le \int_{-h/2}^{h/2} \|g(\cdot,z)\|_2 \|g(\cdot,z)\|_4^2 \, dz
\le 2^{-1/2} \int_{-h/2}^{h/2} \|g(\cdot,z)\|_2^2 \|\nabla_h g(\cdot,z)\|_2 \, dz \\
&\le 2^{-1/2} \left(\sup_z \|g(\cdot,z)\|_2\right) \|g\|_{L^2(C_{a,h})} \|\nabla_h g\|_{L^2(C_{a,h})} \\
&\le 2^{-1/2} \cdot \frac{h^{1/2}}{2} \cdot \frac{h}{\pi} \|\partial_z \mathbf{u}\|_2^2 \|\nabla_h \mathbf{u}\|_2
\le \frac{h^{3/2}}{2\sqrt{2}\pi} \cdot \frac{2}{3\sqrt{3}} \|\nabla \mathbf{u}\|_2^3
= \frac{h^{3/2}}{3\sqrt{6}\pi} \|\nabla \mathbf{u}\|_2^3,
\end{aligned}$$
where we used $\max_{t\in[0,1]} t^2\sqrt{1-t^2} = \frac{2}{3\sqrt{3}}$ (attained at $t^2 = 2/3$). Taking cube roots and using $\|\nabla \mathbf{u}\|_2 = (\pi a^2 h)^{1/2} W$ (Lemma 1(1)) yields
$$C_{\mathrm{AT}} \|\mathbf{u}\|_{L^3(C_{a,h})} \le 3^{-1/2}\left(\frac{2}{\pi}\right)^{2/3} (3\sqrt{6}\pi)^{-1/3} h^{1/2} (\pi a^2 h)^{1/2} W = \frac{\sqrt{2}}{3\sqrt{\pi}}\,\Gamma a^2 W.$$
Hence $\mathrm{Rm}_\omega = a^2 W / \eta \ge 3\sqrt{\pi/2}\,\Gamma^{-1} > 3.759942411946\,\Gamma^{-1}$. $\square$

---

## 4. Theorem 3: Uniform $O(\Gamma^{-1/2})$ Upper Bound for All $\Gamma \ge 2$

**Theorem 3.** *There exists a finite constant $c_2 > 0$, independent of $\Gamma$, such that for every finite right circular cylinder $C_{a,h}$ with $\Gamma = h/a \ge 2$ and insulating exterior,*
$$\mathrm{Rm}_{\omega,\min}(C_{a,h}) \le c_2 \, \Gamma^{-1/2}.$$
*In particular, combining with Corollary 1b, $\mathrm{Rm}_{\omega,\min}(\Gamma) = \Theta(\Gamma^{-1/2})$ as $\Gamma \to \infty$, so $\lim_{\Gamma\to\infty}\mathrm{Rm}_{\omega,\min}(\Gamma) = 0$ and $\inf_{\Gamma > 0} \mathrm{Rm}_{\omega,\min}(\Gamma) = 0$.*

*Proof.* Set $a = 1$ and $\eta = 1$ by rescaling. Fix a smooth radial cutoff $\chi \in C_c^\infty(B_{1/2})$ with $0 \le \chi \le 1$ and $\chi \equiv 1$ on $B_{1/4}$. Note that $\operatorname{dist}(B_{1/2}, \partial C_{1,\Gamma}) = \frac{1}{2}$ and $\operatorname{dist}(B_{3/4}, \partial C_{1,\Gamma}) = \frac{1}{4}$ for *every* $\Gamma \ge 2$. Let $\mathbf{v}(\mathbf{y}) = (\sin y_3 + \cos y_2,\; \sin y_1 + \cos y_3,\; \sin y_2 + \cos y_1)$ be the $2\pi$-periodic ABC(1,1,1) Beltrami field, satisfying $\nabla_{\mathbf{y}} \cdot \mathbf{v} = 0$, $\nabla_{\mathbf{y}} \times \mathbf{v} = \mathbf{v}$, $-\Delta_{\mathbf{y}} \mathbf{v} = \mathbf{v}$, and the exact isotropic cell average
$$\frac{1}{(2\pi)^3}\int_{[0,2\pi]^3} \mathbf{v}(\mathbf{y}) \times \big((\mathbf{e}_j \cdot \nabla_{\mathbf{y}})\mathbf{v}(\mathbf{y})\big)\,d\mathbf{y} = -\mathbf{e}_j \qquad (j = 1, 2, 3).$$
(Verified symbolically in `verify.py`.) For parameters $M > 0$ and $\varepsilon \in (0, 1)$, define the smooth, compactly supported, strictly incompressible velocity field
$$\mathbf{u}_\varepsilon(\mathbf{x}) := M \varepsilon^{-1/2} \nabla \times \big(\varepsilon \chi(\mathbf{x}) \mathbf{v}(\mathbf{x}/\varepsilon)\big) = M \varepsilon^{-1/2} \chi(\mathbf{x}) \mathbf{v}(\mathbf{x}/\varepsilon) + M \varepsilon^{1/2} (\nabla\chi(\mathbf{x})) \times \mathbf{v}(\mathbf{x}/\varepsilon) \in C_c^\infty(B_{1/2})^3.$$
Let $A_\varepsilon \mathbf{B} := \nabla \times (\mathbf{u}_\varepsilon \times \mathbf{B})$ and $\mathcal{L}_{\varepsilon,\Gamma} := -D_\Gamma + A_\varepsilon$ on $\mathcal{H}_{C_{1,\Gamma}}$. Define the homogenized self-adjoint $\alpha^2$-operator
$$\mathcal{L}_{0,\Gamma} := -D_\Gamma - M^2 \nabla \times (\chi^2 \cdot)$$
on $\mathcal{H}_{C_{1,\Gamma}}$ with form domain $\mathcal{V}_{C_{1,\Gamma}}$ and quadratic form $\mathcal{F}_\Gamma(\mathbf{B}) = -M^2 \int_{B_{1/2}} \chi^2 \mathbf{B}\cdot(\nabla\times\mathbf{B})\,dV - \int_{C_{1,\Gamma}} |\nabla\times\mathbf{B}|^2\,dV$.

**Step 1 (Uniform positive eigenvalue of $\mathcal{L}_{0,\Gamma}$ and uniform contour).**
Set $f(r) = (1/16 - r^2)^4$ on $B_{1/4}$ and $0$ outside, $\mathbf{A}_0 = (yf, -xf, 0)$, $\mathbf{B}_1 = \nabla\times\mathbf{A}_0$, $\mathbf{B}_2 = \nabla\times\mathbf{B}_1$, and $\mathbf{B}_0 = \mathbf{B}_1 - \mathbf{B}_2$. Then $\mathbf{B}_0 \in C_c^1(\mathbb{R}^3)^3 \cap \mathcal{V}_{C_{1,\Gamma}}$ is supported in $\overline{B_{1/4}}$ (where $\chi \equiv 1$), and exact rational integration (verified in `verify.py`) yields
$$\int_{B_{1/4}} \mathbf{B}_0 \cdot (\nabla\times\mathbf{B}_0)\,dV = -2\|\mathbf{B}_2\|_2^2 = -\frac{\pi}{1194885120}, \qquad \|\nabla\times\mathbf{B}_0\|_2^2 = \frac{817\pi}{2389770240}, \qquad \|\mathbf{B}_0\|_2^2 = \frac{3197\pi}{7628146606080}.$$
Fix $M := 21$ ($M^2 = 441 > 817/2 = 408.5$). Then for every $\Gamma \ge 2$,
$$\frac{\mathcal{F}_\Gamma(\mathbf{B}_0)}{\|\mathbf{B}_0\|_2^2} = \frac{207480}{3197} =: \gamma_* > 64.898.$$
Hence $\mathcal{L}_{0,\Gamma}$ has a nonempty spectrum in $[\gamma_*, M^4/4]$ (since Young's inequality with $0 \le \chi \le 1$ gives $\mathcal{F}_\Gamma(\mathbf{B}) \le \frac{M^4}{4}\|\mathbf{B}\|_2^2$ and also $\mathcal{F}_\Gamma(\mathbf{B}) \le \frac{M^4}{2}\|\mathbf{B}\|_{L^2(B_{1/2})}^2 - \frac{1}{2}\|\nabla\mathbf{B}\|_{L^2(\mathbb{R}^3)}^2$). Moreover, on any $n$-dimensional subspace $E_n$ with $\mathcal{F}_\Gamma(\mathbf{B}) \ge \frac{\gamma_*}{2}\|\mathbf{B}\|_2^2 \ge 0$, every $\mathbf{B} \in E_n$ obeys
$$\int_{[-1/2,1/2]^3} |\nabla\mathbf{B}|^2\,dV \le \int_{\mathbb{R}^3} |\nabla\mathbf{B}|^2\,dV \le M^4 \int_{B_{1/2}} |\mathbf{B}|^2\,dV \le M^4 \int_{[-1/2,1/2]^3} |\mathbf{B}|^2\,dV.$$
The restriction $\mathbf{B} \mapsto \mathbf{B}|_{[-1/2,1/2]^3}$ is injective on $E_n$ (if it vanishes on $[-1/2,1/2]^3$, then $\|\nabla\mathbf{B}\|_{L^2(\mathbb{R}^3)} = 0$ so $\mathbf{B} = 0$). By min-max, the number of eigenvalues of $\mathcal{L}_{0,\Gamma}$ in $[\gamma_*/2, \infty)$ is at most the number of vector Neumann Laplacian eigenvalues on $[-1/2, 1/2]^3$ not exceeding $M^4$, namely
$$N_0(21) = 3 \cdot \#\big\{(n_1,n_2,n_3)\in\mathbb{Z}_{\ge 0}^3 : \pi^2(n_1^2+n_2^2+n_3^2) \le 21^4\big\} \le 3 \cdot 141^3 = 8409663,$$
completely independent of $\Gamma \ge 2$. By pigeonhole on $[\gamma_*/2, \gamma_*]$ (partitioned into $2 N_0(21)$ subintervals, at least one of which avoids all $\le N_0(21)$ eigenvalues and gives a midpoint at distance $\ge \frac{\gamma_*}{4 N_0(21)}$ from every eigenvalue), there exists $\sigma_\Gamma \in [\gamma_*/2, \gamma_*]$ whose distance to $\sigma(\mathcal{L}_{0,\Gamma})$ is at least $\delta := \frac{\gamma_*}{4 N_0(21)} > 0$. Define the rectangle $\gamma_\Gamma := \partial\big([\sigma_\Gamma, M^4/2] \times [-M^4/2, M^4/2]\big)$. Then $\operatorname{dist}(\gamma_\Gamma, \sigma(\mathcal{L}_{0,\Gamma})) \ge \delta$, $\operatorname{len}(\gamma_\Gamma) \le 3 M^4$, and the Riesz spectral projection $\Pi_{0,\Gamma} = \frac{1}{2\pi i}\oint_{\gamma_\Gamma} (\lambda - \mathcal{L}_{0,\Gamma})^{-1}d\lambda$ is a nonzero orthogonal projection ($\|\Pi_{0,\Gamma}\| = 1$) because $\sup\sigma(\mathcal{L}_{0,\Gamma}) \in [\gamma_*, M^4/4]$ lies strictly inside $\gamma_\Gamma$.

**Step 2 (Spectral splitting and uniform Schur-complement convergence).**
Write $s := \varepsilon^{1/2}$ and set the spectral cutoff $K := \varepsilon^{-5/8} = s^{-5/4}$. Let $P_L := \mathbf{1}_{D_\Gamma \le K^2}$ and $P_H := \mathbf{1}_{D_\Gamma > K^2}$ split $\mathcal{H}_{C_{1,\Gamma}} = V_L \oplus V_H$, with block notation $D_{LL}, A_{LH}$, etc. Equip $\mathcal{V}_{C_{1,\Gamma}}$ with $\|v\|_{H^1}^2 := \|v\|_2^2 + \|\nabla v\|_2^2$ and its dual $H^{-1}$. Since $\mathbf{u}_\varepsilon$ is supported in $B_{1/2} \Subset B_{3/4} \Subset C_{1,\Gamma}$ where $D_\Gamma = -\Delta$, standard interior elliptic regularity on nested balls yields, for every $j \ge 0$ and every $\mathbf{B}_L \in V_L$,
$$\|\mathbf{B}_L\|_{H^j(B_{5/8})} \le C_j K^{\max(0, j-1)} \|\mathbf{B}_L\|_{H^1}, \qquad \|\mathbf{B}_L\|_{H^j(B_{5/8})} \le C_j K^j \|\mathbf{B}_L\|_{L^2},$$
with constants $C_j$ independent of $\Gamma \ge 2$ (using $\|D_\Gamma^r \mathbf{B}_L\|_{L^2} \le K^{2r} \|\mathbf{B}_L\|_{L^2}$ and $\|\nabla\times(D_\Gamma^r \mathbf{B}_L)\|_{L^2} = \|D_\Gamma^{r+1/2} \mathbf{B}_L\|_{L^2} \le K^{2r} \|D_\Gamma^{1/2}\mathbf{B}_L\|_{L^2} = K^{2r}\|\nabla\times\mathbf{B}_L\|_{L^2}$).

*High-frequency coercivity:* For any $\mathbf{w} \in V_H$, $\|\mathbf{w}\|_2 \le K^{-1} \|\nabla\mathbf{w}\|_2$, so $|\langle \nabla\times\mathbf{w}, \mathbf{u}_\varepsilon\times\mathbf{w}\rangle| \le \|\mathbf{u}_\varepsilon\|_\infty K^{-1} \|\nabla\mathbf{w}\|_2^2 \le C_\chi M s^{1/4} \|\nabla\mathbf{w}\|_2^2$. For $s$ sufficiently small (independent of $\Gamma$), $T_{HH}(\lambda) := \lambda + D_{HH} - A_{HH}$ satisfies $\operatorname{Re}\langle T_{HH}(\lambda)\mathbf{w}, \mathbf{w}\rangle \ge \frac{1}{2}\|\nabla\mathbf{w}\|_2^2$ for all $\lambda \in \gamma_\Gamma$, whence $\|T_{HH}(\lambda)^{-1}\|_{H^{-1}\to H^1} \le 2$ and $\|T_{HH}(\lambda)^{-1}\|_{L^2\to L^2} \le 2 K^{-2} = 2 s^{5/2}$.

*Explicit two-term divergence-free corrector:* Note $\mathbf{v}(\mathbf{y})$ is a sum of three rotated copies of $\operatorname{Im}\big(\mathbf{w}_0 e^{i\mathbf{e}_3\cdot\mathbf{y}}\big)$ with $\mathbf{w}_0 = (1, i, 0)$ (so $i\mathbf{e}_3 \times \mathbf{w}_0 = \mathbf{w}_0$, $\mathbf{e}_3\cdot\mathbf{w}_0 = 0$). For $\mathbf{B}_L \in V_L$, define (with $\mathbf{y} = \mathbf{x}/\varepsilon$):
$$\mathbf{g}_0 := M s^3 \nabla \times \big(\chi(\mathbf{x}) (\mathbf{B}_L(\mathbf{x}) \cdot \nabla_{\mathbf{y}})\mathbf{v}(\mathbf{y})\big) \in C_c^\infty(B_{1/2})^3,$$
which is strictly divergence-free (hence in $\mathcal{V}_{C_{1,\Gamma}}$ for all $\Gamma \ge 2$). In the Fourier symbol verified by `verify.py` (with $D = i\mathbf{q} + i s^{-2}\mathbf{m}$, $|\mathbf{m}| = 1$, where $\mathbf{q}$ differentiates $\chi\mathbf{B}_L$ and $\mathbf{p}$ differentiates $\chi$), the residual $\mathbf{r}_0 := -\Delta\mathbf{g}_0 - A_\varepsilon\mathbf{B}_L$ vanishes identically at orders $s^{-5}$ and $s^{-3}$, and its $s^{-1}$ coefficient $\mathbf{r}_0^{(-1)}$ is a pure $|\mathbf{k}_{\mathbf{y}}| = 1$ trigonometric mode satisfying $\nabla_{\mathbf{y}} \cdot \mathbf{r}_0^{(-1)} = 0$ and $-\Delta_{\mathbf{y}} \mathbf{r}_0^{(-1)} = \mathbf{r}_0^{(-1)}$ (so $\nabla_{\mathbf{y}}\times\nabla_{\mathbf{y}}\times\mathbf{r}_0^{(-1)} = \mathbf{r}_0^{(-1)}$). Defining the second divergence-free corrector
$$\mathbf{g}_1 := -s^5 \nabla \times \big(\nabla_{\mathbf{y}} \times \mathbf{r}_0^{(-1)}(\mathbf{x}, \mathbf{y})\big) \in C_c^\infty(B_{1/2})^3,$$
and setting $\mathbf{g} := \mathbf{g}_0 + \mathbf{g}_1$, the residual $\mathbf{r}_1 := -\Delta\mathbf{g} - A_\varepsilon\mathbf{B}_L$ vanishes identically at *all* orders $s^{-6}, \dots, s^{-1}$. The remaining terms are:
- $s^1$: at most degree $2$ in $\mathbf{q}$ (and in $(\mathbf{q}, \mathbf{p})$),
- $s^3$: at most degree $3$,
- $s^5$: at most degree $4$.
Using $\|\mathbf{B}_L\|_{H^b(B_{5/8})} \le C_b K^{b-1}\|\mathbf{B}_L\|_{H^1}$ ($b \ge 1$) and $\|\mathbf{h}\|_2 \le K^{-1}\|\nabla\mathbf{h}\|_2$ for any $\mathbf{h} \in V_H$, every term of $\mathbf{r}_1 + \lambda\mathbf{g}$ satisfies
$$|\langle \mathbf{r}_1 + \lambda\mathbf{g},\, \mathbf{h}\rangle| \le C(M, \chi)\big(s^1 K^{2-2} + s^3 K^{3-2} + s^5 K^{4-2} + s^1 K^{-1}\big)\|\mathbf{B}_L\|_{H^1}\|\nabla\mathbf{h}\|_2 = O(s)\|\mathbf{B}_L\|_{H^1}\|\nabla\mathbf{h}\|_2.$$
Writing $\mathbf{h} := P_H\mathbf{g} - T_{HH}(\lambda)^{-1} A_{HL}\mathbf{B}_L \in V_H$ gives
$$T_{HH}(\lambda)\mathbf{h} = P_H(\mathbf{r}_1 + \lambda\mathbf{g}) - P_H A_\varepsilon P_H\mathbf{g}.$$
Since $\|\mathbf{u}_\varepsilon\|_\infty \|\mathbf{g}\|_2 \le C(M, \chi) s^{-1}(s + s^3 K)\|\mathbf{B}_L\|_{H^1} = O(1)\|\mathbf{B}_L\|_{H^1}$, coercivity yields $\|\nabla\mathbf{h}\|_2 \le C(M, \chi)\|\mathbf{B}_L\|_{H^1}$, hence $\|\mathbf{h}\|_2 \le K^{-1}\|\nabla\mathbf{h}\|_2 = O(s^{5/4})\|\mathbf{B}_L\|_{H^1}$, and therefore for all $\boldsymbol{\phi}_L \in V_L$,
$$|\langle \boldsymbol{\phi}_L, A_{LH}\mathbf{h}\rangle| \le \|\nabla\boldsymbol{\phi}_L\|_2 \|\mathbf{u}_\varepsilon\|_\infty \|\mathbf{h}\|_2 = O(s^{1/4})\|\boldsymbol{\phi}_L\|_{H^1}\|\mathbf{B}_L\|_{H^1}.$$
For the pure-$|\mathbf{k}_{\mathbf{y}}| = 1$ functions $\mathbf{g}$ and $\mathbf{u}_\varepsilon$, integrating by parts $m = 6$ times (using $\mathbf{k}_{\mathbf{y}}\cdot\mathbf{y} = (-i\varepsilon\mathbf{k}_{\mathbf{y}}\cdot\nabla_{\mathbf{x}})$ and interior regularity on $B_{5/8}$) gives:
- $\|P_L\mathbf{g}\|_{L^2} \le C(M, \chi) s (\varepsilon K)^6 \|\mathbf{B}_L\|_{L^2} = O(s^{11/2})\|\mathbf{B}_L\|_{L^2}$, so $\|A_{LH} P_L\mathbf{g}\|_{H^{-1}} = O(s^{9/2})\|\mathbf{B}_L\|_{L^2}$.
- $\|A_{LL}\|_{H^1\to H^{-1}} \le C(M, \chi) s^{-1} (\varepsilon K)^6 = O(s^{7/2})$.
- In $\langle \nabla\times\boldsymbol{\phi}_L, \mathbf{u}_\varepsilon \times \mathbf{g}\rangle$, the leading $O(s^0)$ term equals $-M^2\int_{B_{1/2}}\chi^2(\nabla\times\boldsymbol{\phi}_L)\cdot\mathbf{B}_L\,dV$ plus a zero-mean trigonometric polynomial $\mathbf{Q}(\mathbf{x}/\varepsilon)$ whose nonzero wavevectors all satisfy $|\mathbf{k}_0| \in \{\sqrt{2}, 2\}$ (hence $|\mathbf{k}_0| \ge \sqrt{2}$); $m = 6$ integrations by parts bound this oscillating remainder by $O((\varepsilon K)^6)\|\boldsymbol{\phi}_L\|_{H^1}\|\mathbf{B}_L\|_{H^1} = O(s^{9/2})\|\boldsymbol{\phi}_L\|_{H^1}\|\mathbf{B}_L\|_{H^1}$. All subleading terms of $\mathbf{u}_\varepsilon \times \mathbf{g}$ are $O(s^2)\|\boldsymbol{\phi}_L\|_{H^1}\|\mathbf{B}_L\|_{H^1}$.

Combining these estimates, the exact Schur complement $\mathcal{S}_\varepsilon(\lambda) := \lambda + D_{LL} - A_{LL} - A_{LH} T_{HH}(\lambda)^{-1} A_{HL}$ satisfies
$$\|\mathcal{S}_\varepsilon(\lambda) - \mathcal{S}_0(\lambda)\|_{H^1\to H^{-1}} \le C(M, \chi) s^{1/4} \qquad \forall \lambda \in \gamma_\Gamma,\; \forall \Gamma \ge 2,$$
where $\mathcal{S}_0(\lambda) := \lambda + D_{LL} + P_L M^2\nabla\times(\chi^2\cdot) P_L$.

**Step 3 (Resolvent convergence and existence of an unstable eigenvalue).**
Since $\mathcal{L}_{0,\Gamma}$ is self-adjoint with $\operatorname{dist}(\gamma_\Gamma, \sigma(\mathcal{L}_{0,\Gamma})) \ge \delta$, we have $\|(\lambda - \mathcal{L}_{0,\Gamma})^{-1}\|_{L^2\to L^2} \le \delta^{-1}$. Writing $u = u_1 + u_2$ with $(1 + D_\Gamma)u_1 = f$ and $(\lambda - \mathcal{L}_{0,\Gamma})u_2 = -(\lambda - 1)u_1 - M^2\nabla\times(\chi^2 u_1) \in L^2$ upgrades this to $\|(\lambda - \mathcal{L}_{0,\Gamma})^{-1}\|_{H^{-1}\to H^1} \le C'(M, \chi, \delta)$ uniformly on $\gamma_\Gamma$ and $\Gamma \ge 2$. Since the off-diagonal blocks of $\lambda - \mathcal{L}_{0,\Gamma}$ have $H^1\to H^{-1}$ norm $O(M^2 C_\chi / K) = O(s^{5/4})$, $\mathcal{S}_0(\lambda)$ is uniformly invertible with $\|\mathcal{S}_0(\lambda)^{-1}\|_{H^{-1}\to H^1} \le 2 C'(M, \chi, \delta)$. By Neumann series and the block-LDU inverse formula (whose extra blocks satisfy $\|T_{HH}^{-1}\|_{L^2\to L^2} \le 2 s^{5/2}$, $\|A_{LH}T_{HH}^{-1}\|_{L^2\to H^{-1}} = O(s^{3/2})$, and $\|T_{HH}^{-1}A_{HL}\|_{H^1\to L^2} = O(s)$), we can choose a single small $\varepsilon_0 = \varepsilon_0(M, \chi) > 0$, independent of $\Gamma \ge 2$, such that
$$\sup_{\lambda \in \gamma_\Gamma} \|(\lambda - \mathcal{L}_{\varepsilon_0,\Gamma})^{-1} - (\lambda - \mathcal{L}_{0,\Gamma})^{-1}\|_{L^2\to L^2} \le \frac{1}{2 \cdot 3 M^4} \le \frac{1}{2 \operatorname{len}(\gamma_\Gamma)} \qquad \forall \Gamma \ge 2.$$
Hence $\|\Pi_{\varepsilon_0,\Gamma} - \Pi_{0,\Gamma}\|_{L^2\to L^2} \le \frac{1}{2} < 1$, which implies $\Pi_{\varepsilon_0,\Gamma} \neq 0$ and thus $\sigma(\mathcal{L}_{\varepsilon_0,\Gamma}) \cap \operatorname{int}(\gamma_\Gamma) \neq \emptyset$. Because $\Omega = C_{1,\Gamma}$ and $\partial\Omega$ are bounded, the embedding $\mathcal{V}_{C_{1,\Gamma}} \hookrightarrow \mathcal{H}_{C_{1,\Gamma}}$ is compact (by Rellich–Kondrachov on $C_{1,\Gamma}$ and the compact trace $H^1(C_{1,\Gamma}) \hookrightarrow H^{-1/2}(\partial C_{1,\Gamma})$ controlling the exterior harmonic potential energy $\|\nabla\Phi\|_{L^2(\Omega^c)} \le C\|\partial_n\Phi\|_{H^{-1/2}(\partial\Omega)}$), so $D_\Gamma$ has compact resolvent. Moreover, $A_{\varepsilon_0}$ is $D_\Gamma$-bounded with relative bound $0$ (since $\|A_{\varepsilon_0}\mathbf{w}\|_2 \le \|\mathbf{u}_{\varepsilon_0}\|_\infty \|\nabla\mathbf{w}\|_2 + \|\nabla\mathbf{u}_{\varepsilon_0}\|_\infty \|\mathbf{w}\|_2$ and $\|\nabla\mathbf{w}\|_2 = \|D_\Gamma^{1/2}\mathbf{w}\|_2 \le \delta\|D_\Gamma\mathbf{w}\|_2 + \frac{1}{4\delta}\|\mathbf{w}\|_2$). Thus $\mathcal{L}(\alpha) := -D_\Gamma + \alpha A_{\varepsilon_0}$ is a holomorphic family of type (A) with constant domain $\mathcal{D}(D_\Gamma)$ and compact resolvent for all $\alpha \in \mathbb{C}$ (Kato, Ch. IV, §3.5 & Ch. VII, §2). Every spectral point of $\mathcal{L}_{\varepsilon_0,\Gamma} = \mathcal{L}(1)$ in $\operatorname{int}(\gamma_\Gamma) \subset \{\operatorname{Re}\lambda \ge \gamma_*/2 > 0\}$ is therefore an isolated eigenvalue of finite multiplicity—a strictly growing magnetic eigenmode—and continuity of the discrete spectrum along $\alpha \in [0, 1]$ guarantees a marginal nondecaying eigenmode at some $\alpha_c \in (0, 1)$. Finally, letting $E_0 := \int_{B_{1/2}} |\nabla\times\mathbf{u}_{\varepsilon_0}|^2\,dV < \infty$ (independent of $\Gamma$), we have $W_{C_{1,\Gamma}} = \sqrt{E_0 / (\pi\Gamma)}$, so $\mathrm{Rm}_{\omega,\min}(\Gamma) \le c_2 \Gamma^{-1/2}$ with $c_2 := \sqrt{E_0/\pi}$ for all $\Gamma \ge 2$. $\square$

---

## 5. Forensic Audit of the Wave-5 HPC Campaign (`wave5/PC-1301`)

All 16 shards (`results_0.json`–`results_15.json`, $\Gamma \in \{0.50, 0.75, \dots, 8.00\}$) and `solve.cpp` (SHA-256 recorded in `README.md` and checked by `verify.py`) were audited independently via exact sparse-matrix assembly (`yee_spectral_audit.py`).

### Verified Correct Components
- **`FlowBasis` and enstrophy normalization:** Exact analytic derivatives match central finite differences to $\le 10^{-10}$, $\nabla\cdot\mathbf{u} = 0$ to $\le 2 \times 10^{-11}$, and all 128 saved flow vectors satisfy $|W_{\mathrm{rms}} - 1| \le 3.59 \times 10^{-10}$ (24×24 Gauss–Legendre).
- **Discrete solenoidality:** The staggered Yee matrix satisfies $\nabla_h \cdot (\nabla_h \times \mathbf{E}) \equiv 0$ to machine precision ($\le 10^{-14}$).
- **Staggered axis handling for $m = 1$:** Although `solve.cpp` sets `Br[0, j] = 0` at $r = 0$, the zero area element `rf[0] = 0` decouples that face from Faraday's law and discrete divergence. On a conducting box ($R = 1.5, H = 3.0, \eta_{\mathrm{ext}} = 1, m = 1$), the sparse Yee matrix reproduces the analytic dipole $\mathrm{TE}_1$ decay rate $-(j'_{1,1}/1.5)^2 - (\pi/3)^2 = -2.603271$ as $-2.602892$ ($0.015\%$ error).

### Confirmed Defects and Exact Root Causes
1. **Catastrophic RKC2 instability on all 64 `m = 2` results and all 16 `convergence` tables (CRITICAL):**
   In `solve.cpp` line 568, `estimate_rho_diff()` floors `rc[0]*rc[0]` at `0.04`:
   ```cpp
   double rho_out = eta_ext * (4.0/(dr*dr) + 4.0/(dz*dz) + 4.0*m*m/std::max(rc[0]*rc[0], 0.04));
   ```
   Outside $|z| > \Gamma/2$, the axis cell $r = r_c[0] = \Delta r/2$ has $\eta = \eta_{\mathrm{ext}} \ge 40$, so the true spectral radius $\lambda_{\max}$ of the diffusion operator exceeds `rho_est` by $1.50\times$–$3.11\times$ for $m = 2$ at $24^2, r_{\mathrm{ext}} = 1.6, z_{\mathrm{ext}} = 0.8\Gamma, \eta_{\mathrm{ext}} = 40$ (and reaches $3.27\times$ at $\Gamma = 2, 48^2, r_{\mathrm{ext}} = z_{\mathrm{ext}} = 2.2, \eta_{\mathrm{ext}} = 160$; $3.50\times$ at $\Gamma = 2, 48^2, r_{\mathrm{ext}} = z_{\mathrm{ext}} = 1.6, \eta_{\mathrm{ext}} = 160$; $3.67\times$ at $\Gamma = 8, 48^2, r_{\mathrm{ext}} = 2.2, z_{\mathrm{ext}} = 6.4, \eta_{\mathrm{ext}} = 160$; and $3.70\times$ at $\Gamma = 8, 48^2, r_{\mathrm{ext}} = 2.2, z_{\mathrm{ext}} = 8.8, \eta_{\mathrm{ext}} = 160$, where `s` is also capped at `80`). Consequently, every `m = 2` run blew up exponentially at `rm_lo = 15.0`, with unrestricted spurious growth rates $1297.90$–$22005.88$ (and all-64 `m = 2` max $22134.91$ at `tid = 11`, `helical`), whereas the true sparse-matrix growth rate at $\mathrm{Rm}_\omega = 15.0$ is $-45.78$ to $-15.35$ across the 16 unrestricted flows. Evaluating the exact RKC2 amplification rate $\Delta t^{-1}\ln|R_s(-\lambda_{\max}\Delta t)|$ reproduces the archived `growth_rate_at_crit` across **all 16 `m = 2` unrestricted shards** to maximum relative error **$9.483 \times 10^{-7}$**. Because `convergence_study()` selected the lowest reported `rm_omega_c`, **all 16 `convergence` tables ran on the blown-up `m = 2` flows** (reporting `10.5 = 0.7 * 15` except for the `-1` failure sentinel at `tid = 0, nr = 24, eta_ext = 40`, and growth rates up to $76974.24$ at `tid = 13, nr = 48, eta_ext = 160`, alongside $72428.67$ at `tid = 4`, $68642.60$ at `tid = 15`, and $68512.43$ at `tid = 6`), leaving zero valid convergence tables in the raw HPC outputs.
2. **Marginal pure-diffusion RKC2 stability margin on `m = 1`:** For $m = 1$, $\lambda_{\max}/\rho_{\mathrm{est}} \in [1.02, 1.42]$ across $\Gamma \in [0.50, 8.00]$; at $\Gamma = 8.00$ ($24^2, \eta_{\mathrm{ext}} = 40$), the pure-diffusion step (`s = 27`) yields $\lambda_{\max}\Delta t = 460.90$ for `t_total = 0.63, dt = 0.63/79` ($3.18\%$ below the RKC2 stability cliff $0.653 \cdot 27^2 \approx 476.04$; $462.37$ or $2.87\%$ below at raw `dt = 0.008`), whereas the advection-limited step at $\mathrm{Rm}_\omega = 74.3134$ drops to `s = 8, dt = 1.807e-4, lambda_max * dt = 10.45`. Exact sparse-eigenvalue re-evaluation confirms all `m = 1` unrestricted thresholds for $\Gamma \in [0.75, 8.00]$ agree with archived values to $\le 0.0589\%$ (at $\Gamma = 8.00$: exact $74.2895$ vs archived $74.3134$, $0.0322\%$ diff; archived growth rate $0.0062435$ vs exact $0.0019278$ at $74.3134$, diff $0.0043157$).
3. **Penalty values reported at $\Gamma = 0.50$ (`tid = 0`):** Because `rm_hi = 450.0` lay below threshold, `solve.cpp` wrote penalty values `450 + 20*(-g_hi)` with negative `growth_rate_at_crit`. Exact sparse-matrix bracketing (24-iter bisection) gives $689.6560$ (`unrestricted`), $929.6907$ (`vks`), $553.7170$ (`helical`, lower than `unrestricted`), and no dynamo below $1200$ for `dudley_james`.
4. **Outer boundary condition mismatch:** Although the comments claim a "vertical-field BC", setting `E_tan = 0` on $r = R_{\mathrm{ext}}, z = \pm Z_{\mathrm{ext}}$ enforces $B_n = 0$ (a **perfectly conducting outer shell**), compressing the exterior dipole field.
5. **Non-aligned interface sawtooth:** In `cell_eta()`, there is no smooth 1-cell transition despite the comment; hard jumping across unaligned grid lines produces $\pm 2\%$ sawtooth oscillations in `Rm_c` under simultaneous grid/box/$\eta_{\mathrm{ext}}$ refinement (e.g., Task 2, $\Gamma = 1.0$: `164.47 -> 169.33 -> 162.33 -> 167.87`).
6. **Inability to localize axially:** With only $n_z = 4$ global Chebyshev polynomials spanning $[-\Gamma/2, \Gamma/2]$, `solve.cpp` cannot localize flows in a fixed height $h_0 \ll \Gamma$ and therefore missed the true $\Gamma^{-1/2}$ decay (and failed to beat the spherical optimum $64.45$).

---

## 6. Follow-Up Sparse-Eigenvalue Benchmarks

- **Interface-aligned convergence (Task 6, $\Gamma = 2.0, m = 1$ unrestricted):** Putting $r = 1$ and $z = \pm 1$ on exact cell faces ($\Delta r = \Delta z = 1/n_{\mathrm{in}}$) yields smooth monotone convergence:
  - Fixed box $1.5 \times 1.5, \eta_{\mathrm{ext}} = 40$: $n_{\mathrm{in}} = 12 \to 93.8273$, $16 \to 94.1762$, $20 \to 94.3888$.
  - Fixed $n_{\mathrm{in}} = 16$, box $1.5 \times 1.5$: $\eta_{\mathrm{ext}} = 40 \to 94.1762$, $160 \to 94.7287$, $640 \to 94.8845$, $2560 \to 94.9247$.
  - Moving the conducting outer wall outward at $n_{\mathrm{in}} = 16, \eta_{\mathrm{ext}} = 160$: box $1.5 \to 94.7287$, $2.0 \to 90.3817$, $2.5 \to 88.9947$ (a $6.1\%$ reduction from relaxing the artificial outer shell).
  - Refined $n_{\mathrm{in}} = 20$, box $2.0 \times 2.0, \eta_{\mathrm{ext}} = 640$: $\mathrm{Rm}_{\omega,c} = 90.7195$, frequency $0.6704$.
- **Localized axisymmetric flow in tall cylinders (demonstrating $\Gamma^{-1/2}$ scaling and beating $64.45$):** Embedding the Task 6 flow (supported on $|z| \le 1$) inside passive conducting cylinders of height $\Gamma \in \{2, 3, 4, 5, 6, 8, 10\}$ on aligned grids ($\Delta r = \Delta z = 1/12$, $R_{\mathrm{ext}} = 2.0$, $Z_{\mathrm{ext}} = \Gamma/2 + 1.0$, $\eta_{\mathrm{ext}} = 160$) gives:
  - $\Gamma = 2$: $\mathrm{Rm}_{\mathrm{loc}} = 90.0448$, $\mathrm{Rm}_\omega = 90.0448$, $\mathrm{Rm}_\omega\sqrt{\Gamma} = 127.3425$.
  - $\Gamma = 3$: $\mathrm{Rm}_{\mathrm{loc}} = 92.0159$, $\mathrm{Rm}_\omega = 75.1307$, $\mathrm{Rm}_\omega\sqrt{\Gamma} = 130.1302$.
  - $\Gamma = 4$: $\mathrm{Rm}_{\mathrm{loc}} = 91.8102$, $\mathrm{Rm}_\omega = 64.9196$, $\mathrm{Rm}_\omega\sqrt{\Gamma} = 129.8393$.
  - $\Gamma = 5$: $\mathrm{Rm}_{\mathrm{loc}} = 91.6518$, $\mathrm{Rm}_\omega = 57.9657$, $\mathrm{Rm}_\omega\sqrt{\Gamma} = 129.6152$ (below $64.45$).
  - $\Gamma = 6$: $\mathrm{Rm}_{\mathrm{loc}} = 91.5958$, $\mathrm{Rm}_\omega = 52.8829$, $\mathrm{Rm}_\omega\sqrt{\Gamma} = 129.5360$.
  - $\Gamma = 8$: $\mathrm{Rm}_{\mathrm{loc}} = 91.5754$, $\mathrm{Rm}_\omega = 45.7877$, $\mathrm{Rm}_\omega\sqrt{\Gamma} = 129.5071$.
  - $\Gamma = 10$: $\mathrm{Rm}_{\mathrm{loc}} = 91.5742$, $\mathrm{Rm}_\omega = 40.9532$, $\mathrm{Rm}_\omega\sqrt{\Gamma} = 129.5055$ ($36.5\%$ below $64.45$).

---

## Primary Sources Verified

- A. P. Willis, *Optimisation of the magnetic dynamo*, Phys. Rev. Lett. **109**, 251101 (2012), `arXiv:1209.1559` (verified directly from `OptDynamo.tex`: enstrophy normalization $\mathrm{Rm}_\omega = L^2 \|\boldsymbol{\omega}\|_2 / \lambda$, $\|S\|_2 = \|\boldsymbol{\omega}\|_2$).
- L. Chen, W. Herreman, K. Li, P. W. Livermore, J. Luo & A. Jackson, *The optimal kinematic dynamo driven by steady flows in a sphere*, J. Fluid Mech. **839**, 1–32 (2018), `doi:10.1017/jfm.2017.924` (HAL preprint `hal-04466160` confirmed accessible; insulating BC $\mathrm{Rm}_{c,\min} = 64.45$).
- D. Holdenried-Chernoff, L. Chen & A. Jackson, *A trio of simple optimized axisymmetric kinematic dynamos in a sphere*, Proc. R. Soc. A **475**, 20190308 (2019), `doi:10.1098/rspa.2019.0308` (abstract verified: two-mode axisymmetric spherical flows).
- J. Luo, L. Chen, K. Li & A. Jackson, *Optimal kinematic dynamos in a sphere*, Proc. R. Soc. A **476**(2233), 20190675 (2020), `doi:10.1098/rspa.2019.0675`, `PMC7016542` (Sections 2–4 verified directly: Eq. (2.4) normalization, Eq. (3.2) Proctor bound $\sqrt{3/8}$, Eq. (4.5) Aubin–Talenti constant, Eq. (4.11) lower bound $\frac{3^{5/4}\pi}{4} \approx 3.1009$, Table 1 pseudo-vacuum/perfectly conducting optima $62.06$ and $57.07$).
