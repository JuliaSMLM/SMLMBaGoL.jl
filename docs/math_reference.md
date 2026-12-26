# Mathematical Reference: SMLMBaGoL Collapsed Gibbs Sampler

*Authoritative specification for the current collapsed sampler target
(spatial-model routing update, 2026-04-24).
This file covers the static model. For K-changing moves see:
[split-merge.md](split-merge.md) and [birth-death.md](birth-death.md).*

---

## 1. Problem Context

In single-molecule localization microscopy (SMLM), fluorescent emitters activate stochastically across camera frames. Each activation yields a **localization** $(d_i, \Sigma_i)$: a 2D position with known heteroscedastic uncertainty. A single emitter produces multiple localizations; the number $K$ of physical emitters is unknown.

**Given** $N$ noisy localizations, **determine** $K$, the allocation $z$ of localizations to emitters, and each emitter's position $\theta_k$ with sub-localization precision.

**BaGoL** treats this as a Bayesian mixture model with unknown components. The **collapsed** formulation integrates out emitter positions $\theta_k$ analytically, reducing the state to the discrete allocation vector $z$.

---

## 2. Notation and Glossary

### Data (observed, fixed)

| Symbol | Code | Description |
|--------|------|-------------|
| $N$ | `length(locs)` | Total localizations |
| $d_i = (d_i^x, d_i^y)$ | `loc.x, loc.y` | Position of localization $i$ |
| $\Sigma_i$ | `loc.σ_x, loc.σ_y` | 2$\times$2 covariance of localization $i$ |
| $\Lambda_i = \Sigma_i^{-1}$ | `lp.λ_xx, lp.λ_xy, lp.λ_yy` | Precision matrix of localization $i$ |

### Latent variables

| Symbol | Code | Description |
|--------|------|-------------|
| $K$ | `state.n_active` | Number of emitters |
| $z_i \in \{1,\ldots,K\}$ | `state.assignments[i]` | Allocation of loc $i$ |
| $\theta_k$ | integrated out | True position of emitter $k$ |
| $n_k = |\{i : z_i = k\}|$ | `cs.n` | Localizations in cluster $k$ |

### Sufficient statistics (`ClusterStats`)

| Symbol | Code field | Description |
|--------|------------|-------------|
| $\Lambda_k = \sum_{i: z_i=k} \Lambda_i$ | `Λ_xx, Λ_xy, Λ_yy` | Posterior precision (2$\times$2 symmetric) |
| $\eta_k = \sum_{i: z_i=k} \Lambda_i d_i$ | `η_x, η_y` | Natural parameter |
| $Q_k = \sum_{i: z_i=k} d_i^\top \Lambda_i d_i$ | `quad` | Quadratic form |
| $S_k = \sum_{i: z_i=k} \log|\Sigma_i|$ | `log_det_sum` | Sum of log-determinants |

### Hyperparameters

| Symbol | Code | Default | Description |
|--------|------|---------|-------------|
| $\mu$ | `μ` | 10.0 | Mean localizations per emitter |
| $\alpha$ | `shape` | 2.0 | NegBin shape (1=geometric, $\infty$=Poisson) |
| $\gamma$ | `gamma` or `shape` | 2.0 | DM concentration. Default `nothing` uses $\gamma=\alpha$; explicit `gamma` decouples it. |
| $p$ | derived | $\alpha/(\alpha+\mu)$ | NegBin success probability |
| $\rho$ | `ρ` | 2.0 | Emitter density used only by the flat-spatial legacy Poisson K prior |

### Derived quantities

| Symbol | Description |
|--------|-------------|
| $\hat{\theta}_k = \Lambda_k^{-1}\eta_k$ | Posterior mean position |
| $\Sigma_{\text{post},k} = \Lambda_k^{-1}$ | Posterior covariance |
| $\pi_{\text{locmix}}(\theta) = \frac{1}{N}\sum_j \mathcal{N}(\theta; d_j, \Sigma_j)$ | Locmix spatial prior |

---

## 3. Generative Model

BaGoL supports three spatial targets:

- `spatial_model=:ipp` (option since 0.4.6): emitters form an inhomogeneous Poisson process, intensity $\rho\, g(\theta)$ with a fixed pilot shape $g$ and a learned global density $\rho$; $K \sim \text{Poisson}(\rho A)$ (Section 4.6).
- `spatial_model=:locmix` (default): no explicit prior on $K$; $K$ is regularized by the count model. Its per-emitter factor depends on how the field is partitioned (Section 4.1).
- `spatial_model=:flat`: $K \sim \text{Poisson}(\rho A)$ with a flat spatial prior over area $A$.

`:locmix` (default) normalizes its position prior per partition, so its output depends on the partitioning (dense fields, where precision-DBSCAN percolates into large partitions, are under-counted; measured on matched simulations). `:ipp` is partition-invariant and calibrated for dense fields, but can count a structure alone in its field high: up to 13% in simulated grids with spots 5σ apart, within 1% at 10σ. For close spots `:locmix` is the better choice.

$$n_k \mid \mu, \alpha \stackrel{\text{iid}}{\sim} \text{NegBin}(\alpha,\; p), \quad p = \frac{\alpha}{\alpha+\mu}$$

For the locmix target:

$$\theta_k \sim \pi_{\text{locmix}}(\theta) = \frac{1}{N}\sum_{j=1}^{N}\mathcal{N}(\theta;\, d_j,\, \Sigma_j)$$

For the flat legacy target:

$$\theta_k \sim \text{Uniform}(R), \qquad A = |R|$$

$$d_i \mid z_i, \theta_{z_i} \sim \mathcal{N}(\theta_{z_i},\, \Sigma_i)$$

The total count $N = \sum_k n_k \sim \text{NegBin}(K\alpha, p)$ by the NegBin summation property. The NegBin parameterization gives $E[n_k] = \mu$, $\text{Var}[n_k] = \mu(1 + \mu/\alpha)$.

| Regime | $\alpha$ | Blinking | Distribution |
|--------|----------|----------|--------------|
| dSTORM | 1 | Geometric | Exponential |
| DNA-PAINT | $>1$ | Peaked around $\mu$ | Moderate CV |
| Fixed blinks | $\to\infty$ | Delta at $\mu$ | Poisson limit |

---

## 4. Target Distribution

The sampler targets the collapsed posterior with positions integrated out:

### 4.1 Locmix target (default)

$$\boxed{P(z, K \mid \text{data}) \;\propto\; P_{\text{count}}(N \mid K) \;\times\; P_{\text{DM}}(z \mid K, N) \;\times\; \prod_{k=1}^{K} \text{ML}_{\text{locmix},k}(z)}$$

where:

- $P_{\text{count}}(N \mid K) = \text{NegBin}(N;\; K\alpha,\; p)$ --- total count model
- $P_{\text{DM}}(z \mid K, N)$ --- Dirichlet-Multinomial partition prior (Section 4.4)
- $\text{ML}_{\text{locmix},k}$ --- collapsed marginal likelihood under locmix prior (Section 5)

There is no separate $P(K)$ term in the locmix target. The previous bug was that
`spatial_model=:locmix` constructed a `LocmixSpatial` object but sampler moves
still evaluated flat likelihoods and included the flat Poisson K prior. The
current sampler routes all spatial marginal likelihoods and predictives through:

- `spatial_ml(cs, state.spatial)`
- `spatial_pred(cs, lp, state.spatial)`

so `LocmixSpatial` uses `log_marginal_likelihood_locmix` and
`log_predictive_locmix`, while `FlatSpatial` uses the uniform-area formulas.

**Partition dependence.** Per partition $P$ the
locmix per-emitter term is $\log\pi_{\text{locmix},P}(\hat\theta_k)$ with
$\pi_{\text{locmix},P}$ the mixture of $P$'s own $N_P$ localizations (the $-\log N_P$ is part of
the density), and there is no $K$ prior. The posterior of a field therefore depends on how it
is cut: isolated pairs grouped into larger chains resolve worse, and dense fields, where
DBSCAN percolates into METIS chunks of hundreds of localizations, undercount. `:locmix`
stays the default, with this dependence documented; `:ipp` is the partition-invariant option,
which can count a structure alone in its field high: up to 13% in simulated grids with spots 5σ apart, within 1% at 10σ. For close spots `:locmix` is the better choice.

### 4.2 Flat legacy target

For `spatial_model=:flat`, the target is:

$$\boxed{P_{\text{flat}}(z, K \mid \text{data}) \;\propto\; P_K(K \mid \rho,A) \;\times\; P_{\text{count}}(N \mid K) \;\times\; P_{\text{DM}}(z \mid K,N) \;\times\; \prod_{k=1}^{K} \text{ML}_{\text{flat},k}(z)}$$

with:

$$P_K(K \mid \rho,A) = \text{Poisson}(K;\rho A)$$

and $\text{ML}_{\text{flat},k}$ contains one $-\log A$ term per cluster.
The $A^K$ factor in the Poisson K prior cancels the $A^{-K}$ factor from
$K$ flat spatial priors, leaving a target that is area-independent up to
constants when $K$ changes.

**K! occupied-label multiplicity.** The Poisson prior carries a $-\log K!$ (from
$\text{Poisson}(K;\rho A)=e^{-\rho A}(\rho A)^K/K!$). The sampler state is a *labeled* allocation,
so a canonical partition with $K$ occupied clusters has $K!$ equivalent labelings; the coherent
posterior over unlabeled partitions is $T_{\text{fac}} = K!\,T_1$ (one representative $T_1$ times
the multiplicity). To target $T_{\text{fac}}$, the K-changing moves add
$\Delta_{K!} = \log K'! - \log K!$ ($=+\log(K{+}1)$ for split/birth, $-\log K$ for merge/death),
which exactly cancels the prior's $-\log K!$. This term is **gated on the Poisson-K prior**
(`_uses_poisson_k_prior`) and is a **no-op for `:locmix`**. Exact at fixed hyperparameters; the
$e^{\lambda m}$ empty-emitter thinning carry-through only matters when learning
$\mu/\text{shape}/\rho$. See `docs/split-merge.md` / `docs/birth-death.md` (§9.4).

### 4.3 Decoupled allocation variant

With `allocation_model=:decoupled`, the same spatial and count model are used
but $P_{\text{DM}}(z \mid K,N)$ is omitted. Thus the locmix decoupled target is:

$$P(z,K \mid \text{data}) \propto P_{\text{count}}(N \mid K)\prod_k \text{ML}_{\text{locmix},k}$$

and the flat decoupled target additionally includes $P_K(K\mid\rho,A)$ and
uses $\text{ML}_{\text{flat}}$.

### 4.4 Dirichlet-Multinomial Partition Prior

$$P_{\text{DM}}(z \mid K, N) = \frac{\Gamma(K\gamma)}{\Gamma(\gamma)^K \,\Gamma(N + K\gamma)} \prod_{k=1}^{K} \Gamma(n_k + \gamma)$$

with $\gamma = \alpha$ by default. If the user supplies an explicit `gamma`,
that value is used as a deliberate modeling override. With the default
$\gamma=\alpha$, this prior is the correct conditional distribution of
allocations given $K$ and $N$ under the NegBin count model. It is a mathematical
consequence of the generative model
($P_{\text{count}} \times P_{\text{DM}} = \prod_k \text{NegBin}(n_k) / \binom{N}{n_1 \cdots n_K}$).

For the more general derivation starting from an arbitrary iid emitter-count
family `q(n)`, see [count-family-partition-prior.md](count-family-partition-prior.md).

The DM prior provides a "rich-get-richer" effect that compensates for the combinatorial explosion of allocations at higher $K$ (Stirling number $S(N,K)$ grows rapidly). Without it, the implicit allocation prior is uniform-per-label, which overwhelmingly favors high $K$.

**No separate prior on $K$ for locmix.** The NegBin count model alone
regularizes $K$ under `spatial_model=:locmix`. The flat legacy path retains
the Poisson $K$ prior described in Section 4.2.

**Code:** `_log_dm_partition`, `partition_prior`, and `_uses_poisson_k_prior`
in `src/collapsed_moves.jl`.

### 4.5 Joint vs Marginal Mode (Round 11)

**Important:** The joint mode (highest-probability individual allocation) is typically at lower $K$ than the marginal mode $P(K \mid \text{data}) = \sum_z P(z, K \mid \text{data})$. This is because the DM prior assigns very low probability to each specific allocation at high $K$, but the marginal sums over an enormous number of such allocations.

Thermodynamic integration (Round 11) confirmed the marginal peaks near Q-PAINT's MAP $K$, while individual allocations at that $K$ score lower than allocations at lower $K$. This creates a K-mixing challenge for the collapsed sampler (see Section 9.1).

### 4.6 Inhomogeneous Poisson process target (`spatial_model=:ipp`, option)

**Model.** Emitters are a marked inhomogeneous Poisson process on the field with intensity
$\lambda(\theta) = \rho\, g(\theta)$. The marks are the localization counts
$n_k \sim \text{NegBin}(\alpha, p)$. $\rho$ is the global emitter density (emitters per
$\mu\text{m}^2$, learned), and $g$ is a **fixed**, dimensionless pilot shape built once from all
localizations (after `se_adjust`, before partitioning):

$$g(\theta) = \frac{A_{\text{field}}\,\kappa_h(\theta)}{N_{\text{all}}},\qquad
\kappa_h(\theta) = \frac{\sum_{j=1}^{N_{\text{all}}} \mathcal{N}(\theta;\, d_j,\, h^2 I)}{m_h(\theta)}$$

with $h$ = `intensity_bandwidth` (default $0.2\,\mu\text{m}$) and $m_h(\theta)$ the mass of the
kernel at $\theta$ inside the field's bounding box (edge correction), so $g$ is not depleted at
the field edge. $\mu$ does not enter $\lambda$. $g$ is stored on a grid of spacing $h/4$ covering
the box plus $4h$ (kernels truncated at $4h$, floor at one isolated kernel's value at the
truncation radius so $g>0$) and read by bilinear interpolation of the stored $\log g$ (one lookup per
$\log g(\hat\theta)$, no $\log$ in the hot path). **Normalization:** the final lookup
$\exp(\text{bilinear}(\log g))$ (floor, interpolation, edge correction in place) is shifted in $\log g$
so that its integral over the box, computed by tensor 4-point Gauss--Legendre quadrature on each
grid cell (clipped to the box), equals $A_{\text{field}}$ (unit test P2 checks it with an
independent 8-point rule to $10^{-6}$). A finite realization of a homogeneous field has
$g \approx 1$ only in expectation; $g$ at a localization includes that localization's own kernel
(no leave-one-out), an inflation of about $1/(2\pi h^2 \rho_{\text{loc}})$ ($\rho_{\text{loc}}$
the localization density), negligible in dense fields and noticeable in sparse ones.

**Target.** For partition $i$ ($n_i$ localizations including overlap copies), with exposure
$A_i' = A_{\text{field}}\, n_i/N_{\text{all}}$ in both its spatial area and its Poisson prior,

$$\boxed{\log T_i(z) = \sum_{k}\big[\log\text{ML}_{\text{flat},k}^{(\text{no }A)} + \log\rho + \log g(\hat\theta_k)\big]
+ \log P_{\text{DM}}(z\mid K,N_i) + \log\text{NegBin}(N_i;\, K\alpha, p) - \rho A_i' + \text{const}}$$

This is the sampler's target: `spatial_ml(cs, ::IntensitySpatial)` $= \log\text{ML}_{\text{flat}}(\text{cs}, \log A_i') + \log g(\hat\theta)$
(the flat marginal carries $-\log A_i'$), the Poisson$(\rho A_i')$ prior carries
$+K\log(\rho A_i')$, so the $A_i'^{\,K}$ cancels and each cluster contributes $\rho\, g(\hat\theta_k)\,\text{ML}^{(\text{no }A)}$.
The $K!$ occupied-label correction ($\Delta_{K!}$, Section 4.2) cancels the prior's $-\log K!$
exactly as for flat. $\hat\theta_k = \Lambda_k^{-1}\eta_k$ is the cluster posterior mean:
$g$ enters as the saddle point of $\text{ML}\times E_{\text{post}}[g]$, accurate because $g$
varies on the scale $h \gg$ the posterior spread. The spatial factor of an empty cluster is
$0$; its predictive is $-\log A_i' + \log g(\text{position})$. MAP-N positions, covariances
and posterior images keep the flat Gaussian cluster moments (a stated approximation).

**Reduction.** For $g \equiv 1$ the target is exactly `:flat` with the Poisson$(\rho A)$ prior
(Section 4.2): same per-cluster terms, same K-move ratios, same learned $\rho$
(unit test P1; the standalone chain with a constant map reproduces `:flat` assignment by
assignment).

**$\rho$ conditional.** The pooled update is the corrected flat one:
$\rho \mid z \sim \text{Gamma}(a + \sum_i K_i,\; 1/(b + \sum_i A_i'))$ with $K_i$ all active
clusters of partition $i$ (no overlap masking). The exposure is $\sum_i A_i'$ because
$\int_{\text{region } i} g \approx A_{\text{field}}\, n_i/N_{\text{all}}$ ($g \propto$ localization
density), so the conditional is unchanged from flat. With `rho=nothing`, $\rho$ starts at
$N_{\text{all}}/(\mu_0 A_{\text{field}})$ ($\mu_0$ the initial $\mu$) rather than the prior mean, so runs
that never sync start from a data-scaled density; `rho=` fixes it (with `learn_rho=false`).

**Partition consistency.** $g$ is one global map, $\rho$ is global and the exposures sum to the
field, so for separated groups with no overlap the target of the union equals the product of the
group targets up to a $z$-independent constant (the $\log N_i!$ of the count/DM factorization and
$-\rho\sum A_i'$), whatever the cut (unit test P3). With overlap copies the product of partition
targets approximates the unpartitioned posterior as for every model; $\sum K_i$ and
$\sum A_i'$ both include the duplicates, so $\hat\rho$ carries a bias set by the duplicated
emitter counts relative to the duplicated exposure (small; measure it rather than assume it).
The $\mu$/shape overlap masks are unchanged and a separate approximation.

Exact partition consistency holds under these conditions: DM allocation with $\gamma$ = shape (the
default coupling), the Poisson $K$ prior on, fixed hyperparameters ($\mu$, shape, $\rho$) and a fixed
map, and groups separated beyond the map/likelihood reach with no overlap copies. Other allocation
settings (`:decoupled`, `:categorical`, or $\gamma \ne$ shape) do not inherit it, and neither does a
run with learned hyperparameters or overlap copies beyond the approximation described above.

**Retained convention.** $\rho$ is the density of emitters with at least one localization, and the
per-cluster count terms are not zero-truncated (the existing flat + Poisson convention, no
$e^{\lambda m}$ carry-through). The omitted term is $-K\log(1-p_0)$ in the count target
(with matching terms in the $\mu$/shape conditionals), $p_0 = (\alpha/(\alpha+\mu))^\alpha$:
about $0.01$ at $\alpha=3,\mu=10$ and $0.09$ at $\alpha=1$. The all-emitter alternative
(exposure $A(1-p_0)$ for $\rho$) is future work (0.5 design), as is the cluster-process model.

**Exposure and degenerate fields.** Partitioned `run_bagol` uses the unpadded bounding box of all
localizations as $A_{\text{field}}$ (the map is normalized over it). A zero-extent field falls back to
the padded per-partition areas with a warning, and the map is normalized over the padded box of all
localizations. Standalone `run_collapsed_chain` uses the `UniformSpatialPrior` area (padded,
floored, positive for singleton, collinear or co-located data) exactly as `:flat`, with the map
normalized over the same box. With a supplied `intensity_map` the exposure is
$A_{\text{field}}\, n/N_{\text{all}}$ of that map. `k_prior=:none` uses per-partition padded areas.

**Motion.** With `motion=:linear` the motion model's own spatial prior is used (flat position,
Gaussian velocity), as for every `spatial_model`; this is logged once per run.
`k_prior=:poisson` adds a Poisson $K$ prior to the motion model's flat position prior.

**Known limits.** The per-emitter factor $\rho g$ is the density of independent emitters at the
observed density: dense random fields are calibrated, but isolated designed structures
(rulers, origami) can be counted high when their spots are about 5σ apart, more than under the
default locmix model, and the flat Occam volume factor $-\tfrac12\log|\Lambda_k|$ still penalizes splitting
co-located emitters. `spatial_model=:locmix` selects that default prior.

**Diagnostics.** `IPPTarget(map)` returns a labeled target, including $-\log K!$,
like `DMFlatTarget`. `exact_posterior` uses `label_multiplicity=:factorial` by default
for both, adding $\log K!$ to obtain the canonical target above. The detailed-balance
and birth/death drivers likewise add that correction for flat and IPP targets with a
prebuilt non-constant map. $\rho$'s conditional cannot be validated by fixed-$\rho$
detailed balance and is unit-tested (P5).

**Archive replay.** Built-in accumulators read assignments and Gaussian cluster moments
and can replay every model. An accumulator that evaluates the spatial prior needs the
original partition model and exposure via `spatial=`; otherwise recorded archives throw
at first spatial use. Code-0 archives retain the legacy flat placeholder. Motion-model
replay is unsupported.

The map stores `logg`, grid origin `x0, y0`, one `spacing`, its normalization `box`,
`n_all`, and `bandwidth`. Use `field_box(locs)` for the unpadded field box (`nothing`
for zero extent), `field_area(map)` for its area, `exposure(map, n)` for a partition's
share, and `IntensitySpatial(map, n)` to construct that partition's spatial model.
Map construction rejects grids exceeding `2^27` cells (1 GiB for the Float64 grid);
increase the bandwidth or reduce the field if this guard fires.

**Code:** `IntensityMap`, `build_intensity_map`, `IntensitySpatial` in `src/intensity.jl`;
`IPPTarget` in `src/diagnostics/target.jl`; exposure and map routing in `_run_bagol_collapsed`
and `run_collapsed_chain`.

---

## 5. Collapsed Marginal Likelihood

### 5.1 Locmix prior version (grid-based, saddle-point)

$$\log\text{ML}_{\text{locmix},k} = (1 - n_k)\log(2\pi) - \tfrac{1}{2}S_k - \tfrac{1}{2}(Q_k - \eta_k^\top \Lambda_k^{-1}\eta_k) - \tfrac{1}{2}\log|\Lambda_k| + \log\pi_{\text{locmix}}(\hat{\theta}_k)$$

This is the saddle-point (Laplace plug-in) approximation to the exact integral. Round 11 confirmed the saddle-point error is $<0.02$ per cluster --- negligible.

**Code:** `log_marginal_likelihood_locmix(cs, grid)` in `src/cluster_stats.jl`.

### 5.2 Flat prior version

For `spatial_model=:flat`, replace the locmix prior term with the uniform
spatial density:

$$\log\text{ML}_{\text{flat},k} = (1 - n_k)\log(2\pi) - \tfrac{1}{2}S_k - \tfrac{1}{2}(Q_k - \eta_k^\top \Lambda_k^{-1}\eta_k) - \tfrac{1}{2}\log|\Lambda_k| - \log A$$

**Code:** `log_marginal_likelihood(cs, log_area)` in `src/cluster_stats.jl`.

### 5.3 Exact locmix integral (O(N) per cluster)

$$\text{ML}_k^{\text{exact}} = \frac{1}{N}\sum_{j=1}^{N} \text{ML}_{\text{flat}}(\text{cs}_k \cup \{\text{virtual}_j\})$$

Each term adds localization $j$ as a "virtual observation" and computes the flat-prior ML.

The sampler uses the grid saddle-point approximation for speed.

### 5.4 Predictive probabilities

For any spatial model:

$$\log p_{\text{pred}}(d_i \mid D_k) = \log \text{ML}(D_k \cup \{d_i\}) - \log \text{ML}(D_k)$$

Implementation dispatch:

| Spatial model | ML function | Predictive function |
|---------------|-------------|---------------------|
| `LocmixSpatial` | `log_marginal_likelihood_locmix` | `log_predictive_locmix` |
| `FlatSpatial` | `log_marginal_likelihood` | `log_predictive` |
| `IntensitySpatial` | `log_marginal_likelihood` $+ \log g(\hat\theta)$ | ratio of those; empty: $-\log A_i' + \log g(\text{pos})$ |

**Code:** `spatial_ml`, `spatial_pred` in `src/cluster_stats.jl`.

### 5.5 ClusterStats operations

All operations are $O(1)$ via additive sufficient statistics:

$$\text{add\_loc}(k, i): \quad \Lambda_k \mathrel{+}= \Lambda_i,\;\; \eta_k \mathrel{+}= \Lambda_i d_i,\;\; Q_k \mathrel{+}= d_i^\top \Lambda_i d_i,\;\; S_k \mathrel{+}= \log|\Sigma_i|,\;\; n_k \mathrel{+}= 1$$

`remove_loc` is the exact inverse. `LocPrecision` caches per-localization contributions.

**Code:** `ClusterStats`, `LocPrecision`, `add_loc`, `remove_loc` in `src/cluster_stats.jl`.

---

## 6. Localization Mixture Prior

### 6.1 Definition

$$\pi_{\text{locmix}}(\theta) = \frac{1}{N}\sum_{j=1}^{N}\mathcal{N}(\theta;\, d_j,\, \Sigma_j)$$

**Key properties:**

- **No area dependence.** The $-\log|R|$ penalty from the uniform prior is eliminated.
- **Split-neutral at $d=0$.** Both sub-clusters see the same concentrated prior mass.
- **Split-positive at $d > 0$.** Each cluster's prior peaks near its own data.
- **Residual Occam effect.** The $-\frac{1}{2}\log|\Lambda_k|$ term creates a per-cluster penalty of $\approx -\log(n_k)$ that the locmix only partially compensates. This is a fundamental property of Bayesian marginal likelihood.

### 6.2 Grid approximation (`LocmixGrid`)

Evaluate $\log\pi_{\text{locmix}}(\theta)$ on a 2D grid ($3\sigma_{\max}$ margin, $\sigma_{\max}/2$ resolution). Bilinear interpolation in log-space gives $O(1)$ evaluation.

**Code:** `LocmixGrid`, `build_locmix_grid`, `log_prior_locmix` in `src/cluster_stats.jl`.

---

## 7. MCMC Moves

### 7.0 Move Selection

| Move | Probability | Function | $K$ change |
|------|-------------|----------|-----------|
| Gibbs allocation sweep | 50% | `gibbs_allocation_sweep!` | Fixed |
| Split/merge | 25% $\times \max(1, \mathrm{round}(N/10\mu))$ | `propose_split_merge!` | $\pm 1$ |
| Birth/death | 25% $\times$ `n_bd_substeps` | `propose_birth_death!` | $\pm 1$ |

**Split/merge burst:** When split/merge is selected, one attempt is made per ten emitters expected in the piece
($N/\mu$), at least one, so that a wrongly split emitter is offered its merge equally often at any piece size.
$\mu$ is fixed during the burst; the number must not follow the current $K$.

**BD burst:** When birth/death is selected, `n_bd_substeps` (default 5) sequential BD attempts are made.

### 7.1 Gibbs Allocation Sweep ($K$ fixed)

$$P(z_i = k \mid z_{-i}, K, \text{data}) \;\propto\; (n_{-i,k} + \gamma) \;\times\; p_{\text{pred}}(d_i \mid D_k^{-i})$$

The $(n_{-i,k} + \gamma)$ factor is the **DM allocation weight**. The code
proposes from the spatial predictive and applies an MH correction for the DM
factor. Under `allocation_model=:decoupled`, the correction is 1. Sole
occupants are skipped to maintain $K$.

**Clusters that are not weighed.** Most clusters are too far from a localization to take it. A cluster $k$ is left
out when an upper bound on its weight is below $e^{-50}$ of the weight $w_{\text{ref}}$ of one cluster that is
weighed, the one the localization was just taken from. With a flat position prior the predictive is a normal density,

$$w_k = \mathcal N(\delta;\,0,\,S), \qquad S = \Sigma_l + \Lambda_k^{-1}, \qquad \delta = d_l - \hat\theta_k .$$

$S \succeq \Sigma_l$ gives $|S| \ge |\Sigma_l|$, and the x-y part of $\delta$, of length $d$, gives
$\delta^\top S^{-1}\delta \ge d^2/(s_l + s_k)$ for any $s_l$, $s_k$ no smaller than the largest variance of the x-y
blocks of $\Sigma_l$ and $\Lambda_k^{-1}$. The code takes the largest sum of absolute values along a row, which is
such a bound for unequal and correlated uncertainties too (Gershgorin). Under `:ipp` and `:locmix` the weight carries
the ratio of prior densities $g(\hat\theta_{k \cup l})/g(\hat\theta_k) \le e^{h_k}$, with
$h_k = \max\log g - \log g(\hat\theta_k)$; $h_k = 0$ under `:flat`. In $D$ dimensions, then,

$$\log w_k \le -\tfrac D2\log 2\pi - \tfrac12\log|\Sigma_l| + h_k - \frac{d^2}{2(s_l+s_k)},$$

and the cluster is left out when the right side is below $\log w_{\text{ref}} - 50$.

**Why the target is unchanged.** At most 32767 clusters exist (labels are 16-bit), so those left out hold less than
$32767\,e^{-50} = 6\times10^{-18}$ of the summed weight. That is below the rounding of the sum itself,
$2^{-53} = 1.1\times10^{-16}$, so the draw is the draw over all clusters to within that rounding. The 50 is this
requirement and not a tuned number: $53\log 2 + \log 32767 = 47.1$. The bound is a statement about the exact weights.
For a localization whose covariance is almost singular the computed weights are themselves dominated by rounding, with or
without the rule: at uncertainties of 10 nm, above a correlation of about $1 - 10^{-5}$ for a position of 50 μm, and
earlier for larger positions or smaller uncertainties. When the reference explains the localization badly the bound
moves out with it, up to weighing every cluster. Birth/death uses the same rule for the choice of a destination. Linear-motion and
multi-cue clusters have no such bound here and are always weighed.

**Code:** `gibbs_allocation_sweep!`, `_near_clusters!` and `_position_bound` in `src/collapsed_moves.jl`.

### 7.2 Split/Merge --- see [split-merge.md](split-merge.md)

Two neighboring localizations are drawn from the data alone. In one cluster, they seed a split
of it; in two, a merge of the two. The draw is the same in both directions and cancels. The MH
log ratio of a split contains (a merge takes its negative):

$$\log\alpha = \Delta_{\text{spatial}} + \Delta_{\text{partition}} + \Delta_{\text{count}} + \Delta_{K\text{-prior}} + \Delta_{K!} - \log q_{\text{scan}}$$

where $q_{\text{scan}}$ is the density of the final restricted Gibbs scan,
$\Delta_{\text{spatial}}$ is computed with `spatial_ml` and $\Delta_{K\text{-prior}}$ is:

$$\Delta_{K\text{-prior}} =
\begin{cases}
\log P_K(K'\mid\rho,A)-\log P_K(K\mid\rho,A), & \text{FlatSpatial}\\
0, & \text{LocmixSpatial}
\end{cases}$$

### 7.3 Birth/Death --- see [birth-death.md](birth-death.md)

The MH log ratio has the same target terms as split/merge; its proposal term
$\Delta_{\text{proposal}}$ holds the choice of the localization or singleton and of the
destination. Destination choices use `spatial_pred` so birth/death follows the selected
spatial target.

### 7.4 Hierarchical Updates ($\mu$, $\alpha$, and flat/ipp $\rho$)

Every `sync_interval` iterations, $\mu$ and $\alpha$ are updated by a short
**multiplicative random-walk MH burst** pooled across all partition states, and
(flat and ipp targets only) $\rho$ is conjugate-updated. Each burst runs $N$ steps
(default 50), caching the count log-likelihood across steps so only the proposal
is recomputed:

$$\theta' = \theta \cdot e^{\varepsilon}, \quad \varepsilon \sim \mathcal{N}(0, s^2)$$

The conditional posterior is tight when there are many clusters, so a single
fixed-scale step rejects almost everything (the old stepwise/stuck behaviour).
The $N$-step burst plus **Robbins--Monro scale adaptation** —
$s \leftarrow \mathrm{clamp}(s\,e^{0.5(\hat a - 0.3)},\, 0.002,\, 1)$ toward a
~30% acceptance target $\hat a$ — restores mixing. **Adaptation runs during
burn-in only**; the post-burn-in chain is fixed-scale MH, so ergodicity is
preserved.

**The $\alpha$ (shape) likelihood depends on the allocation model.** The per-cluster
count product $\prod_k \text{NB}(n_k;\alpha,p)$ equals
$P(N\mid K)\,P_{\text{DM}}(z\mid\gamma{=}\alpha)$ up to an $\alpha$-constant factor
($N!/\prod_k n_k!$), so it is the correct $\alpha$-likelihood **only when $\gamma$ is
tied to $\alpha$** — the default `allocation_model=:dm` with `gamma=nothing`. When
$\gamma$ is fixed, or under `:decoupled`/`:categorical`, the DM term does not depend on
$\alpha$; then $\alpha$ enters the target **only** through the total-count model, and the
update uses $\log\text{NB}(N; K\alpha, p)$ (= `_log_count_posterior`, identical to the
$\Delta_{\text{count}}$ term of the K-moves). Using the per-cluster product there would
inject a spurious $P_{\text{DM}}(\gamma{=}\alpha)$ factor (a shape-dependent bias,
$\sim1.4$ nats measured). $\mu$ needs no such branch: it enters only the count model
(the DM factor is $\mu$-independent). **Code:** the
`allocation_model===:dm && gamma===nothing` branch in `_update_shape_collapsed_global!`.

**Hyperpriors:** $\mu \sim \text{Gamma}(2, 5)$, $\alpha \sim \text{Gamma}(2, 1)$.
The bare `run_bagol` and `run_collapsed_chain` keywords `μ_prior_shape`, `μ_prior_scale`,
`shape_prior_shape`, `shape_prior_scale`, `ρ_prior_shape`, and `ρ_prior_rate` control
these priors (the last is a rate; the others use Gamma shape/scale). These are not
`BaGoLConfig` fields.
**Bounds:** $\mu \in [1, 500]$, $\alpha \in [0.5, 50]$.

The density parameter $\rho$ is conjugate-updated when the target uses a Poisson $K$
prior: by default for `FlatSpatial` and `IntensitySpatial` (Section 4.6), or explicitly
with `k_prior=:poisson` under motion.
In the partitioned `run_bagol` path with the flat or ipp target and Poisson $K$ prior, partition $i$ is given the
area $A_i' = A_{\text{field}}\, n_i/N_{\text{all}}$ ($A_{\text{field}}$: bounding box
of all localizations, computed once; $n_i$: localizations of partition $i$ including
overlap copies; $N_{\text{all}}$: all input localizations) in both its flat spatial
prior and its Poisson prior, so the areas cancel at fixed $\rho$ and the clustering
target is unchanged. The full conditional is then exactly conjugate,
$\rho \mid z \sim \text{Gamma}(a+\sum_i K_i,\, 1/(b+\sum_i A_i'))$, with $K_i$ all
active clusters of partition $i$ (no overlap masking: halo copies carry their own area
share) and $\sum_i A_i'$ the exposure, so $\rho$ is the emitter density. Summing the
padded, floored, overlapping partition areas instead biases it low (the floor caps it
near $1/(\mu\,9\pi\sigma^2)$). The default prior is $\text{Gamma}(2, b)$ with
$b = 300\,\sigma^2$ ($\sigma^2$ the median of $\sigma_x\sigma_y$ over the localizations;
$0.03\,\mu\text{m}^2$ at $\sigma = 10$ nm), an area without emitters in units of the
localization uncertainty. It is negligible on fields of many emitters. It cannot be scaled
with the field instead: the bounding box of one lone emitter is its own scatter, and a rate
proportional to that box lets the density run up and splits the emitter. Set another rate
with the `run_bagol` keyword `ρ_prior_rate` (not a `BaGoLConfig` field). A zero-extent field
falls back to the padded partition areas with a warning. `k_prior=:none` and locmix have no
$\rho$ in the target, and the single-chain path (`run_collapsed_chain`) uses its own padded
area as the exposure. For `LocmixSpatial`,
$\rho$ is not part of the target, and the diagnostics report `NaN` for it.

**Code:** `_update_mu_collapsed_global!`, `_update_shape_collapsed_global!` ($N$-step
adaptive bursts in `run_bagol`, one step of fixed size in `run_collapsed_chain`) and
`_update_rho_collapsed_global!` in `src/hierarchical.jl`.

---

## 8. MAP-N Estimation

### 8.1 Dahl consensus (preferred default)

$$z_{\text{Dahl}} = \arg\min_t \sum_{i<j}\left(\mathbf{1}[z_i^t = z_j^t] - \text{PSM}_{ij}\right)^2
= \arg\min_t \sum_{i<j,\; z_i^t = z_j^t}\left(1 - 2\,\text{PSM}_{ij}\right),$$

since the two sums differ by $\sum_{i<j}\text{PSM}_{ij}^2$, which is the same for every sample. The second runs over
the pairs within clusters only. Samples closer than the rounding of the sums are ranked by the first.

**Code:** `estimate_dahl(samples, locs, psm)`, `_closest_to_psm` in `src/mapn.jl`.

### 8.2 Overlap-Hungarian matching

Uncertainty via law of total variance:

$$\Sigma_{\text{total}} = E[\text{Var}(\theta \mid z)] + \text{Var}[E(\theta \mid z)]$$

**Code:** `estimate_mapn_overlap(samples, locs, dahl_assignments)` in `src/mapn.jl`.

### 8.3 Other methods

| Method | Function | Notes |
|--------|----------|-------|
| Collapsed (histogram + Hungarian) | `estimate_mapn_collapsed` | Mode of $K$ histogram + iterative matching |
| PSM thresholding | `estimate_mapn_psm` | Union-Find on PSM $\geq 0.5$ |
| VI greedy | `estimate_vi_greedy` | Minimize expected variation of information |
| Final-state only | `extract_emitters` | Single sample, fallback only |

---

## 9. Known Limitations

### 9.1 K-mixing at large N (Round 11)

**The collapsed sampler has a fundamental K-mixing limitation at large $N$.** The joint mode is at lower $K$ than the marginal mode because the DM prior assigns very low probability to each specific high-$K$ allocation, but there are exponentially many. Thermodynamic integration confirmed the marginal peaks near Q-PAINT's MAP $K$, but the sampler converges to much lower $K$.

**Why Fazel's approach doesn't suffer:** The original RJMCMC does NOT collapse positions. At good positions, the joint $P(\theta, z, K)$ has high probability at correct $K$. Collapsing creates the Occam factor that penalizes individual high-$K$ allocations.

**Brute-force validation:** At $N = 6$, 4/4 PASS. Target is correct at all $N$; only mixing degrades.

### 9.2 Saddle-point locmix

Error $<0.02$ per cluster (Round 11). Not significant.

### 9.3 Hierarchical learner feedback

Under-splitting $\to$ higher $\mu/\alpha$ $\to$ count model shifts toward lower $K$ $\to$ reinforcing. Secondary effect of K-mixing failure.

### 9.4 Merge DB guard (Fix A) and the peak-K vs Dahl distinction (2026-07-02)

*The present move (Section 7.2) draws the two seeds first and lets them decide between split and
merge, so the case this guard handled cannot arise and the guard is gone. The record stays
because the results below were made with it.*

**Fix A --- merge detailed-balance seed-compatibility guard.** A merge draws two reverse-split
seeds with no one-per-cluster constraint; when both land in the same pre-merge cluster
(`is_in_b[1]`), no reverse split can recreate that seed pair, so the true reverse density is $0$.
The Jain-Neal reverse scan never re-scans the seeds and previously fabricated a positive reverse
density $\to$ DB violation $\to$ over-merge $\to$ $K$ biased **down** (grows with cluster size;
invisible at the $N=6$ brute-force). The guard sets $\log q_{\text{alloc,rev}} = -\infty$,
restoring EXACT DB (gate-checkers `dev/detailed_balance_check.jl` + `dev/birth_death_db_check.jl`
report max relative residual $6\times10^{-16}$).

**peak-K vs Dahl.** With Fix A + the $\Delta_{K!}$ term (§4.2), the co-located case is corrected
upward (25 nm hexamer: $K$-mode $5\to6$). On the default `:locmix` config with well-separated
emitters, the **peak-K** estimator (`estimate_mapn_collapsed`, histogram-mode of per-iteration
$K$) shows a 15--20 pt recovery drop --- but this is an **estimator artifact**: the **Dahl**
consensus estimator (`estimate_dahl`, the production MAP-N) is robust, its mean-K staying at
truth (paired $M=300$: Dahl $0.985/0.975/0.965 \to 0.93/0.955/0.955$; mean-K $1.07/2.04/4.05$).
Fix A removed an over-merge that had masked a *diffuse, wandering* upward bias in the locmix
$K$-marginal; peak-K reads the inflated mode, while Dahl's PSM consensus averages the wandering
over-split cut back out (well-separated cuts have no stable fault line; a persistent split at
$d/\sigma\approx0$ would move the PSM and Dahl would follow). The residual locmix upward
$K$-marginal bias (the collapsed co-location Occam defect, §9.1) is an **open target-refinement
thread** --- fix at the target level, not by restoring the DB-violating over-merge. **Recovery
gates use Dahl, not peak-K.**

---

## 10. Partitioned BaGoL

Precision-weighted DBSCAN partitioning, optional bridge refinement, parallel
chains per partition, one list of emitters from the partitions' lists (Section 10.3). See
`src/partition.jl`, `src/partitioned.jl`.

### 10.1 Precision-weighted DBSCAN

Two localizations are neighbors if:

$$\frac{\|d_i-d_j\|}{\bar{\sigma}_i+\bar{\sigma}_j} < \texttt{partition\_sigma}$$

where $\bar{\sigma}_i$ is the geometric mean localization uncertainty.

The public `min_partition_size`/`min_size` parameter uses standard DBSCAN
minimum-points semantics: it counts the point itself. Internally
`precision_neighbors` excludes self, so the implementation passes
`max(min_size - 1, 0)` to the neighbor-count threshold.

### 10.2 Bridge refinement

Precision-weighted DBSCAN can merge separate dense objects through a sparse
transitive bridge. When `bridge_ratio > 0`, each DBSCAN cluster is refined:

1. Compute each point's within-cluster precision-neighbor count.
2. Define core points as those with neighbor count at least
   `ceil(bridge_ratio * median_degree)`.
3. Find connected components of the core-only graph.
4. Keep components with at least `min_split_size` points.
5. Assign pruned bridge points and undersized core fragments to the nearest
   retained component.

If fewer than two retained components remain, the original DBSCAN cluster is
kept unchanged. `bridge_ratio=0.0` disables this pass and preserves the old
plain-DBSCAN behavior.

### 10.3 Oversized partitions and overlap

Clusters larger than `max_partition_size` are split by METIS on a
precision-weighted kNN graph. Optional overlap localizations (copies of a
neighbor's) are added around sub-partition boundaries so local chains have
spatial context. A piece reports the emitters most of whose
localizations are core in it.

Near a cut that rule can report an emitter twice or not at all. Two estimates
from different pieces, made from the localization sets $S_a$ and $S_b$, are of one
emitter when their distance is below $2\sqrt{\operatorname{tr}C_a + \operatorname{tr}C_b}$
and, with $H$ the localizations that both pieces hold,

$$|S_a \cap S_b| > \tfrac12\, |(S_a \cup S_b) \cap H| .$$

Without copies ($H$ empty) the distance alone decides, and it must also be below
`partition_sigma` times the median uncertainty. An emitter that both
report, or neither, is computed again from $S_a \cup S_b$: number, position and
covariance are those of Section 5.5 for that set, so a localization that both
estimates used counts once. An emitter that neither reports is returned only if
most of $S_a \cup S_b$ is in no reported emitter.

**Code:** `_flag_cuts!` in `src/partition.jl`; `match_across_partitions` and
`combine_partitions` in `src/partitioned.jl`.

---

## 11. Diagnostic Target Types

The finite-state diagnostics use explicit target marker types:

| Target type | Spatial model | Allocation model | Explicit K prior |
|-------------|---------------|------------------|------------------|
| `DMFlatTarget` | flat | DM | $\text{Poisson}(\rho A)$ |
| `DirectNegBinFlatTarget` | flat | direct NegBin assignment form | $\text{Poisson}(\rho A)$ |
| `DecoupledTarget` | flat | decoupled | $\text{Poisson}(\rho A)$ |
| `IPPTarget(map)` | ipp (fixed prebuilt map) | DM | $\text{Poisson}(\rho A)$, labeled convention |
| `DMLocmixTarget` | locmix | DM | none |
| `DirectNegBinLocmixTarget` | locmix | direct NegBin assignment form | none |
| `DecoupledLocmixTarget` | locmix | decoupled | none |

`DM*Target` and `DirectNegBin*Target` are algebraically identical within the
same spatial model; tests verify their exact posterior distributions match.
The diagnostics route sampler runs through `_diagnostic_sampler_kwargs(td)` so
a flat target is tested against `spatial_model=:flat`, a locmix target against
`spatial_model=:locmix`, and an `IPPTarget` against `spatial_model=:ipp` with the same
`intensity_map`.

---

## 12. References

1. Fazel, M. *et al.* Nature Communications **13**, 7152 (2022).
2. Miller & Harrison. JASA **113**(521):340--356 (2018).
3. Jain & Neal. JCGS **13**(1):158--182 (2004).
4. Green. Biometrika **82**(4):711--732 (1995).
5. Dahl. In *Bayesian Inference for Gene Expression and Proteomics*, 201--218 (2006).
6. Rastelli & Friel. Statistics and Computing **28**(5):1169--1186 (2018).
