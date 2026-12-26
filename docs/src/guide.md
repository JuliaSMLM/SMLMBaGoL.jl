```@meta
CurrentModule = SMLMBaGoL
```

# User Guide

This guide covers the everyday workflow: running [`run_bagol`](@ref), choosing model and
sampler options, reading what comes back, producing standard reports, scaling to large
datasets, and dropping down to the chain directly. For the underlying statistics see the
[Mathematics](math/index.md) section.

## Before you run

BaGoL groups localizations that already carry a per-localization position uncertainty. Check
the following before running:

- **Input** — a `SMLMData.SMLD` (e.g. a `BasicSMLD`) of 2D fitted localizations
  (`Emitter2DFit`), or a `Vector{Emitter2DFit}` together with a `camera`. Each localization
  must carry its fitted uncertainty `σ_x`, `σ_y` — that precision is what BaGoL groups by.
  A localization with an infinite `σ_x` or `σ_y`, as fitters mark a failed fit, is left out with a
  warning that counts them. Other impossible values (`NaN`, `σ ≤ 0`, an invalid `σ_xy`) stop the run.
- **Cleaned input** — spurious detections and multi-emitter fits (one localization standing
  for two or more emitters) should be removed in preprocessing first; BaGoL assumes each
  localization is a real observation of a single emitter.
- **Units** — positions and uncertainties are in **micrometers (μm)** throughout.
- **Uncertainties** — BaGoL assumes the reported `σ` is correct. When `σ` is underestimated,
  BaGoL over-splits one emitter into several; if that is a risk, add `se_adjust=:auto` so it
  estimates and folds in the excess error first (see [Uncertainty correction](#Uncertainty-correction)).

A good first call is just

```julia
result_smld, diagnostics = run_bagol(smld)              # or: run_bagol(smld; se_adjust=:auto)
```

## Running BaGoL

The single entry point is [`run_bagol`](@ref). It accepts an `SMLMData.SMLD`:

```julia
using SMLMBaGoL, SMLMData

result_smld, diagnostics = run_bagol(smld)
```

or a `Vector` of localizations together with a camera:

```julia
result_smld, diagnostics = run_bagol(locs; camera=camera)
```

It returns a tuple `(result_smld, diagnostics)`:

- `result_smld` — a `BasicSMLD` whose `emitters` are the grouped emitters
  (`Emitter2DFit`, each carrying a posterior position uncertainty). Their field `photons`
  holds the **number of localizations** of the emitter, not photons.
- `diagnostics` — a [`BaGoLDiagnostics`](@ref) summarizing the posterior (see
  [What you get back](#What-you-get-back)).

Positions and uncertainties are in **micrometers (μm)** throughout.

The localizations of all data sets (`dataset`) of the input are taken as **one recording** of one
field: localizations at the same place in two data sets are the same emitter. Run different samples
one by one.

## Key options

`run_bagol(smld; …)` exposes the model and sampler controls (defaults shown):

```julia
result_smld, diagnostics = run_bagol(smld;
    n_iterations       = 4000,    # total MCMC iterations
    burn_in            = 2000,    # iterations discarded before recording
    μ                  = nothing, # mean localizations per emitter (nothing = estimate from data)
    shape              = 2.0,     # count-distribution shape (1 = dSTORM/exponential, >1 = peaked/DNA-PAINT)
    learn_distribution = true,    # learn the count distribution: true | false | :mu | :shape
    se_adjust          = 0.0,     # extra localization uncertainty τ (μm), added in quadrature;
                                  #   use :auto to estimate τ from the data
    partition_sigma    = 3.0,     # precision-weighted DBSCAN threshold in σ units (Inf = no partitioning)
    sync_interval      = 100,     # iterations between global μ/shape updates
    posterior_pixel_size = 0.001, # Rao-Blackwellized posterior image pixel size in μm (1 nm; 0.0 to disable)
)
```

`learn_distribution` controls hyperparameter learning: `true` learns both `μ` and `shape`,
`false` fixes both, and `:mu` / `:shape` learn only one. Passing anything else throws an
`ArgumentError`.

!!! tip "Unicode keyword"
    `μ` is typed in the Julia REPL as `\mu` followed by `Tab`. The count-distribution shape
    ``\alpha`` is passed as the `shape` keyword — there is no separate `α` keyword.

### Advanced: model choices

Three options select the statistical model itself. All are validated — an unrecognized
value throws an `ArgumentError`.

| Option | Values (default first) | Meaning |
|---|---|---|
| `spatial_model` | `:locmix`, `:ipp`, `:flat` | The spatial prior on emitter positions: the localization-mixture prior (`:locmix`, the default; it normalizes its position prior per partition, so its output depends on the partitioning, and dense fields, where precision-DBSCAN percolates into large partitions, are under-counted), an inhomogeneous Poisson process (`:ipp`: a fixed pilot intensity map times a learned global density; partition-invariant and calibrated for dense fields, but it can count a structure alone in its field high: up to 13% in simulated grids with spots 5σ apart, within 1% at 10σ. For close spots `:locmix` is the better choice), or a flat (uniform) prior (`:flat`). `intensity_bandwidth` (default `0.2` μm) sets the `:ipp` pilot-map bandwidth. |
| `allocation_model` | `:dm`, `:decoupled`, `:categorical` | The partition prior over localization-to-emitter assignments. `:dm` is the Dirichlet-Multinomial partition prior. |
| `k_prior` | `:auto`, `:poisson`, `:none` | Gating of the emitter-count (`K`) prior. `:auto` uses the spatial model's default policy; `:poisson` is only valid with `spatial_model=:ipp` or `:flat` and throws otherwise. |

The defaults (`:locmix` + `:dm` + `:auto`) are the recommended configuration; `spatial_model = :ipp` is the option for dense fields. See
[Priors](math/priors.md) for what each prior is.

### Split/merge and birth/death tuning

```julia
result_smld, diagnostics = run_bagol(smld;
    n_restricted_scans = 5,   # Jain-Neal restricted Gibbs scans per split/merge proposal
    n_bd_substeps      = 5,   # birth/death substeps per iteration
    gamma              = nothing, # DM concentration γ (nothing ties it to `shape`)
)
```

## What you get back

Alongside the grouped `BasicSMLD`, `run_bagol` returns a [`BaGoLDiagnostics`](@ref) with:

- `n_emitters` — MAP-N number of emitters
- `posterior_k` — posterior over the total emitter count of the field: `posterior_k[k+1]` =
  recorded iterations whose total `K` (summed over partitions) was `k`; normalize for `P(K)`.
  Where a large region is cut into pieces with overlap copies, each cluster counts as the
  fraction of its localizations that are its own piece's, so each emitter whose
  localizations straddle a cut counts about once (it would count twice without the
  weighting; 1.04-1.07 on average in one simulated test, as overlap bands are partial)
- `acceptance_rates` — per-move MCMC acceptance rates
- `final_μ`, `final_shape` — learned count-distribution parameters
- `posterior_image` — Rao-Blackwellized super-resolution posterior image (or `nothing`):
  each cluster's posterior position density integrated over each pixel and summed over the
  recorded iterations (`Float64`, emitters per pixel; divide by `n_iterations - burn_in` for
  the expected emitter count per pixel); clusters are weighted by core fraction, as in `posterior_k`.
  It is a dense matrix over the field, 8 bytes per pixel: 5.0 GB (4.7 GiB) for a 25 µm × 25 µm field at the
  default 1 nm pixel, 0.2 GB at 5 nm
- `se_adjust` — the applied uncertainty correction `(τx, τy)` in μm, or `nothing`
- `convergence_trace` — per-sync `K`/μ/shape trace for burn-in assessment
- `count_trace` — the field's emitter count at every recorded iteration (`posterior_k` is its
  histogram); [`count_rhat`](@ref) compares it between runs

### Is the run sane?

A quick checklist on the returned `diagnostics`:

- **`posterior_k`** — is the field's emitter count concentrated or smeared across many `K`?
  Normalize it for `P(K)` with `posterior_k ./ sum(posterior_k)`; a broad histogram means the
  data does not pin down `K`. (The [convergence trace](math/hierarchical.md) shows the same thing over
  iterations.)
- **`acceptance_rates`** — the split / merge / birth / death rates should be nonzero, i.e. the
  chain is actually exploring `K`. All-zero `K`-move acceptance means it is stuck at one `K`.
- **`convergence_trace`** — the `K` / μ / shape traces should settle before `burn_in`; if they
  are still trending at the end, raise `n_iterations` and `burn_in`.
- **[`count_rhat`](@ref)** — for a count you will report, run twice with different seeds and
  compare: `count_rhat(d1, d2)` returns `rhat`, the average count of each run and their
  relative `difference`. An `rhat` above 1.2 means the two disagree by more than their own
  fluctuations. If the difference matters to you, double `n_iterations` and `burn_in` and run
  both again.
- **`final_μ`, `final_shape`** — the learned blink statistics. A surprisingly large `final_μ`
  usually signals under-splitting (too few emitters, each absorbing too many localizations).
- **`se_adjust`** — when you used `:auto`, this is the `τ` that was applied; a large value
  means the reported `σ` was badly underestimated. Exactly 8 nm, with a warning, means that the field was
  too small to measure it (see [Uncertainty correction](#Uncertainty-correction)).

## Uncertainty correction

BaGoL assumes the reported localization uncertainties are correct. When they are
underestimated, BaGoL can split one true emitter into several. [`estimate_se_adjust`](@ref)
infers the missing uncertainty `τ` from the data, and [`apply_se_adjust`](@ref) folds it
into each localization in quadrature (`σ² + τ²`) before grouping. The simplest path is to
let `run_bagol` do both:

```julia
result_smld, diagnostics = run_bagol(smld; se_adjust=:auto)  # estimate τ, then apply it
diagnostics.se_adjust                                         # the (τx, τy) that was applied
```

The method requires `g_start_um` above the root. The unchanged 8 nm default suits
τ below 8 nm. For larger τ, such as
16 nm, call `estimate_se_adjust(smld; g_start_um=0.03)` on isolated molecules and pass the
estimate as a numeric `se_adjust`. Starting below the root can find a spurious,
too-small τ through under-merged groupings. The finder reports `start_overmerged`
from `m(g_start) < g_start` at the first E-step (false if there is no evaluation).
When `m(g_start) ≥ g_start`, it warns with both values in nm, and `:auto` stops with an
error that gives the refused estimate: from such a start, close molecules merged into one
group cannot be told from a larger τ, and a larger start gives the merged molecules the same
false value. In a field too small to tell, where the scatter of the localizations is within what their σ
and an ordinary extra error give by chance, `:auto` warns and goes on with the start value, 8 nm. So `:auto` never applies more than
8 nm. Measure a larger τ on isolated molecules (well apart, one spot each) and pass it as a numeric
`se_adjust`.

The automatic estimator is **isotropic** — it finds a single scalar `τ`, then reports and
applies it as `(τx, τy)` with `τx = τy`. Its initial M-step grid is 0–14 nm and extends
when the top qualifies, up to the numerical `tau_max_um` cap (default 50 nm).
This evaluates the same right-biased KS rule over the range the data need.
A result with `censored=true` has `converged=false`: `tau_hat_um` is a lower bound
at the cap, not a root. `:auto` never applies a
censored result: pass a numeric `se_adjust` (μm), or estimate τ on a subset with
`estimate_se_adjust`. Uncensored estimates are still applied when unconverged,
with a progress-line note. Direct finder results include `grid_top_um`,
`tau_max_um`, and `n_boot_censored`, the count of bootstrap replicates censored at
the same cap. You can also pass a known `τ` directly
(`se_adjust=0.012`), or a per-axis tuple. The correction self-guards against double-applying
to a localization set that was already corrected upstream. See
[Uncertainty Correction](math/se_adjust.md) for the estimator.

## Standard reports

[`compute_report`](@ref) collects metrics from a run (optionally against ground truth);
the companion writers and plotters produce files and figures:

```julia
report = compute_report(result_smld, diagnostics;
    true_positions = sim.true_positions,   # optional ground truth
    locs_smld      = sim.smld)
write_report(report;  output_dir="output")
plot_report(report;   output_dir="output")                 # requires CairoMakie
render_report(sim.smld, result_smld; output_dir="output")  # requires SMLMRender
```

[`plot_report`](@ref) and [`render_report`](@ref) are package extensions: they activate
when you load `CairoMakie` and `SMLMRender`, respectively.

## Large datasets

`run_bagol` automatically partitions large datasets with precision-weighted DBSCAN
clustering, runs the partitions in parallel with synchronized global hierarchical updates,
and merges emitters found on both sides of a cut. Run with threads enabled
(`julia --threads=auto`) to use the parallelism.

```julia
result_smld, diagnostics = run_bagol(smld;
    partition_sigma    = 3.0,    # DBSCAN neighbor threshold in σ units
    max_partition_size = 1000,   # split larger partitions with METIS
    overlap            = :auto,  # boundary overlap for cross-partition context
    sync_interval      = 100)    # iterations between global μ/shape updates
```

With many localizations per emitter, raise `max_partition_size` to about 12 times that number
(2500 at 200 localizations per emitter). Dense regions are cut into pieces of at most this many
localizations, and an emitter on a cut is seen in two pieces; in dense simulated fields, pieces of
about five emitters gave counts 9 to 14% high, and pieces of twelve were within 2%. `run_bagol`
warns when it cuts pieces that small.

A region no wider than about one emitter is never cut, however many localizations it has. Its
memory grows with the square of that number, so take fixed markers out of the data first, or set
`skip_partition_size` to leave out regions of at least that many localizations.

## Advanced: direct chain access

The sections above cover the standard workflow — run, choose options, check the diagnostics,
make reports, scale up. The rest of this page is for custom statistics and low-level control.

For full control of the sampler, [`run_collapsed_chain`](@ref) runs the collapsed Gibbs chain
directly with a configurable set of accumulators:

```julia
result = run_collapsed_chain(locs;
    n_iterations = 10000, burn_in = 2000,
    accumulators = AbstractAccumulator[
        EmitterCountHist(),
        PosteriorImage(pixel_size=0.001),
        PSMAccumulator(),
    ])
```

### Accumulators

Accumulators collect statistics from the chain without storing full samples:

- [`EmitterCountHist`](@ref) — histogram of `K` per iteration
- [`PosteriorImage`](@ref) — Rao-Blackwellized posterior image (each cluster's posterior density integrated over each pixel)
- [`NNDistHist`](@ref) — nearest-neighbor distance histogram between emitter positions
- [`PartitionSamples`](@ref) — thinned assignment vectors for MAP-N estimation
- [`PSMAccumulator`](@ref) — posterior similarity matrix (co-assignment frequencies) for
  the Dahl / PSM / VI estimators

### MAP-N estimators

All operate on stored assignment samples. PSM-based methods require a [`PSMAccumulator`](@ref):

- [`estimate_dahl`](@ref) — Dahl consensus partition (preferred default)
- [`estimate_mapn_collapsed`](@ref) — histogram-mode `K` + Hungarian matching
- [`estimate_mapn_psm`](@ref) — PSM thresholding with Hungarian refinement
- [`estimate_vi_greedy`](@ref) — variational-inference greedy approximation
- [`estimate_mapn_overlap`](@ref) — overlap-aware Hungarian matching

## Configuration object

[`BaGoLConfig`](@ref) bundles the model and sampler settings into a struct for the
pipeline / config-driven path, with the converged defaults (`4000`/`2000`/`sync100`,
`se_adjust=:auto`). Construct it and pass it to `run_bagol(smld, cfg)`.
