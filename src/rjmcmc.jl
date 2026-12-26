# Main BaGoL API

# One assignment sample is kept for the emitter list every _MAPN_THIN recorded iterations.
const _MAPN_THIN = 5

# Pieces cut from a larger partition should hold this many times `_locs_per_spot`, which reads
# 1.2 (single emitters) to 1.7 (hexamers with 3σ sides) times the localizations per emitter. In
# dense simulated fields the count was within 2% at 12 emitters per piece and up to 14% high
# at 5, where a large share of the emitters lies on a cut.
const _MIN_SPOTS_PER_PIECE = 6
const _ADVISED_SPOTS_PER_PIECE = 8

"""
    _with_rng(f, rng::Xoshiro)

Run `f()` with the current task drawing from `rng`: the task's random stream is set to
`rng`'s state, the advanced state is stored back in `rng` afterwards, and the task's own
stream is restored. Lets a partition chain keep one stream across the tasks that run it.
"""
function _with_rng(f, rng::Xoshiro)
    task_rng = Random.default_rng()
    saved = copy(task_rng)
    copy!(task_rng, rng)
    try
        return f()
    finally
        copy!(rng, task_rng)
        copy!(task_rng, saved)
    end
end

# ============================================================================
# se_adjust — independent (residual) localization-error correction
# σ²_eff = σ²_CRLB + τ²  (quadrature variance add, per axis; τ in μm). Standalone
# path; in the integrated pipeline σ is corrected upstream (SMLMClustering) and
# se_adjust stays 0, self-guarded against an already-σ-corrected SMLD.
# ============================================================================

"""
    _resolve_tau(se_adjust, n) -> (τx, τy)

Normalize an `se_adjust` spec into per-localization τ vectors (length `n`, μm):
`Real` → both axes/all locs; `(τx,τy)` tuple → per-axis; length-`n` vector →
per-loc (both axes); `(τx_vec, τy_vec)` → per-loc per-axis. All τ must be ≥ 0.
"""
function _resolve_tau(se, n::Int)
    τx, τy = if se isa Real
        v = Float64(se); (fill(v, n), fill(v, n))
    elseif se isa Tuple{<:Real, <:Real}
        (fill(Float64(se[1]), n), fill(Float64(se[2]), n))
    elseif se isa Tuple{<:AbstractVector, <:AbstractVector}
        (length(se[1]) == n && length(se[2]) == n) ||
            throw(ArgumentError("se_adjust per-axis vectors must each have length n_locs=$n"))
        (Float64.(se[1]), Float64.(se[2]))
    elseif se isa AbstractVector
        length(se) == n ||
            throw(ArgumentError("se_adjust per-loc vector length $(length(se)) != n_locs $n"))
        v = Float64.(se); (v, copy(v))
    else
        throw(ArgumentError("se_adjust must be a scalar, (τx,τy) tuple, length-n vector, or (τx_vec,τy_vec); got $(typeof(se))"))
    end
    (any(<(0.0), τx) || any(<(0.0), τy)) &&
        throw(ArgumentError("se_adjust τ values must be ≥ 0 (μm)"))
    return τx, τy
end

"""
    _inflate_sigma(e::AbstractEmitter, τx, τy) -> same concrete type as `e`

Copy of `e` with σ inflated in quadrature per axis: σ_x'=√(σ_x²+τx²),
σ_y'=√(σ_y²+τy²); σ_xy and all other fields unchanged. Generic over
`SMLMData.AbstractEmitter`, so the standard `Emitter2DFit` and the GaussMLE
`Emitter2DFitSigma` (with its fitted PSF-σ) both flow through with their
concrete type and every field preserved — no conversion, no information loss.
(2D se_adjust: only σ_x/σ_y are touched.)
"""
function _inflate_sigma(e::SMLMData.AbstractEmitter, τx::Real, τy::Real)
    return _with_sigma_xy(e, sqrt(Float64(e.σ_x)^2 + τx^2), sqrt(Float64(e.σ_y)^2 + τy^2))
end

# Copy `e` with the σ_x, σ_y fields replaced, preserving its concrete type and
# every other field. Field-reflection reconstruction (reviewed contract: assumes
# a positional constructor matching `fieldnames` — holds for SMLMData's emitter
# structs). `fieldcount(T)` keeps the `ntuple` length compile-time-stable; the
# new σ are `convert`-ed to the source field eltype so a Float32 emitter stays
# Float32. Runs once per localization at se_adjust application, not in the MCMC
# hot loop.
@inline function _with_sigma_xy(e, sx::Real, sy::Real)
    T = typeof(e)
    SX = convert(typeof(e.σ_x), sx)
    SY = convert(typeof(e.σ_y), sy)
    return T(ntuple(i -> (f = fieldname(T, i); f === :σ_x ? SX : f === :σ_y ? SY : getfield(e, i)),
                    fieldcount(T))...)
end

"""
    _maybe_apply_se_adjust(locs, metadata, se_adjust, force_se_adjust)
        -> (locs, tau_applied, msg::String)

Apply se_adjust σ-inflation unless τ is all-zero, or the SMLD is already
σ-corrected (`metadata["sigma_corrected"]==true`) and `force_se_adjust` is false
(apply-once guard). `tau_applied` is `(τx, τy)` (μm; representative max for per-loc
τ) when applied, else `nothing`. Returns possibly-new locs, `tau_applied`, log line.
"""
function _maybe_apply_se_adjust(locs, metadata, se_adjust, force_se_adjust::Bool)
    n = length(locs)
    n == 0 && return locs, nothing, ""
    τx, τy = _resolve_tau(se_adjust, n)
    (any(>(0.0), τx) || any(>(0.0), τy)) || return locs, nothing, ""   # all-zero → no-op
    already = get(metadata, "sigma_corrected", false) === true
    if already && !force_se_adjust
        @warn "run_bagol: input SMLD is already σ-corrected (metadata sigma_corrected=true); skipping se_adjust to avoid double-counting τ. Pass force_se_adjust=true to override."
        return locs, nothing, ""
    end
    already && @warn "run_bagol: applying se_adjust on top of an already σ-corrected SMLD (force_se_adjust=true) — τ is intentionally double-counted."
    inflated = [_inflate_sigma(locs[i], τx[i], τy[i]) for i in 1:n]
    tau_applied = (maximum(τx), maximum(τy))
    msg = "  se_adjust applied: σ inflated in quadrature (max τx=$(round(1000*tau_applied[1], digits=1)) nm, max τy=$(round(1000*tau_applied[2], digits=1)) nm)"
    return inflated, tau_applied, msg
end

# The τ (μm) that se_adjust=:auto applies, or an error. The search needs a start above its
# root. It misses it (m(g_start) ≥ g_start, or no root below the cap) for one of two reasons:
# - The scatter within the groups at the start is more than the reported σ and an extra error of
#   5 nm give by chance. Then τ is about as large as the start or larger, or close molecules
#   merged into one group look like extra error and the search climbed to a self-consistent but
#   false τ. The two cannot be told apart, so the run stops.
# - The scatter is chance: a few localizations with a large σ. In simulated fields of 1 to 16
#   separate molecules this was up to 40% of the runs at σ = 15 nm. The data do not say what τ is,
#   and the run goes on with the start, the largest τ the search covers. For separate molecules
#   that gave the right count as often as the value found, and no correction left single
#   molecules split in 30% of these fields; spots closer than about 3σ can come out as one.
# No E-step with a pair to compare: nothing to estimate.
const _SCATTER_BY_CHANCE = 0.001        # probability below which the scatter is not chance
function _auto_se_adjust_from_finder(finder)
    if isempty(finder.instr)
        @warn "se_adjust=:auto: no group holds two localizations, so tau cannot be estimated; no correction is applied."
        return 0.0
    end
    finder.censored || !finder.start_overmerged || return finder.tau_hat_um
    start = first(finder.instr)
    g0 = round(start.g_nm; digits = 2)
    if start.p_chance >= _SCATTER_BY_CHANCE
        @warn "se_adjust=:auto: this field holds too little data to measure the extra localization error. The run goes on with $g0 nm, the start of the search, which may be too large: molecules closer than about three times the localization error can come out as one, and the uncertainties too large. Measure the extra error on more isolated molecules and pass it as a numeric se_adjust (μm), or 0.0 for none." probability_of_scatter_by_chance = round(start.p_chance; sigdigits = 2)
        return start.g_nm / 1000
    end
    finder.censored && throw(ErrorException(
        "se_adjust=:auto finder found no self-consistent tau at or below " *
        "tau_max_um=$(finder.tau_max_um) μm (censored at the cap). " *
        "This signals over-merging or a model mismatch. " *
        "Pass a numeric se_adjust (μm), or estimate tau on a subset with estimate_se_adjust."))
    τ = round(1000 * finder.tau_hat_um; digits = 2)
    throw(ErrorException(
        "se_adjust=:auto refused its own estimate of $τ nm: the search started at $g0 nm, " *
        "which was not above the self-consistent tau, so the result cannot be told from " *
        "molecules closer than the localization error being merged. A larger start does not " *
        "settle it: merged close molecules give the same false value from above. Measure " *
        "the extra error on isolated molecules (well apart, one spot each) and pass it as a " *
        "numeric se_adjust (μm), or 0.0 for none."))
end

"""
    apply_se_adjust(smld, se_adjust; force_se_adjust=false) -> BasicSMLD

Return a copy of `smld` with per-localization σ inflated in quadrature by
`se_adjust` (σ² → σ² + τ², per axis; see `run_bagol`'s `se_adjust`). No-op
(returns `smld` unchanged) if `se_adjust` is 0 or the SMLD is already σ-corrected
(unless `force_se_adjust`). The copy's metadata says so (`"sigma_corrected" => true`), so
neither `run_bagol` nor a second call adds the error again. Used by renders to display the
localization uncertainty BaGoL actually used.
"""
function apply_se_adjust(smld::SMLMData.SMLD, se_adjust; force_se_adjust::Bool=false)
    md = hasproperty(smld, :metadata) ? smld.metadata : Dict{String,Any}()
    locs, tau, _ = _maybe_apply_se_adjust(smld.emitters, md, se_adjust, force_se_adjust)
    tau === nothing && return smld
    marked = merge(md, Dict{String,Any}("sigma_corrected" => true))    # the input keeps its own
    return SMLMData.BasicSMLD(locs, smld.camera, smld.n_frames, smld.n_datasets, marked)
end

# ============================================================================
# Main API: run_bagol returns (BasicSMLD, BaGoLDiagnostics)
# ============================================================================

"""
    run_bagol(smld::SMLD; kwargs...) -> (BasicSMLD, BaGoLDiagnostics)

Run BaGoL analysis on an SMLD. Returns grouped emitters as BasicSMLD and diagnostics.
The field `photons` of a returned emitter holds its **number of localizations**, not photons.
The localizations of all data sets of `smld` are taken as one recording of one field; run
different samples one by one.

Uses precision-weighted DBSCAN to partition localizations, then runs parallel
collapsed Gibbs MCMC on each partition with global hierarchical updates.

# Count Model
n_j ~ NegBin(shape, shape/(shape + μ)) localizations per emitter (mean μ), where:
- `μ=nothing`: Mean locs per emitter; starts at `μ_prior_shape * μ_prior_scale`
  (10.0 with default hyperpriors, matching `BaGoLConfig().μ`). A learned μ stays within 1 to
  500, and a start outside is moved to the nearer end.
- shape = 1: geometric (dSTORM), shape > 1: peaked (DNA-PAINT)

# Partitioning Arguments
- `partition_sigma=3.0`: DBSCAN threshold in sigma units (Inf = no partitioning, whatever
  `max_partition_size`)
- `min_partition_size=0`: Minimum locs per partition (smaller clusters dropped as noise)
- `max_partition_size=1000`: Cut partitions larger than this many localizations into pieces.
  Raise it when emitters have many localizations, to about 12 times the localizations per
  emitter (2500 at 200): an emitter on a cut is seen in two pieces, and pieces of a few
  emitters gave counts up to 14% high in dense simulated fields. `run_bagol` warns when it
  cuts pieces that small. A partition no wider than about one emitter is never cut.
- `bridge_ratio=0.0`: Optional DBSCAN bridge refinement strength
- `min_split_size=3`: Minimum core component size for bridge refinement
- `skip_partition_size=typemax(Int)`: Leave out regions of at least this many localizations

# Uncertainty Correction (standalone — leave 0 in the integrated pipeline)
- `se_adjust=0.0`: Deliberately differs from `BaGoLConfig`'s `:auto`, so bare
  and test calls do not run the finder. Independent extra position error τ (μm) is
  added in quadrature to the per-loc CRLB σ (σ²_eff = σ² + τ²). Accepts a scalar or
  `(τx, τy)` tuple (per-axis), a length-N vector (per-loc), or `(τx_vec, τy_vec)`. Corrects
  BaGoL under-grouping when CRLB underestimates the true localization error. If the
  input SMLD is already σ-corrected (`metadata["sigma_corrected"]==true`), se_adjust
  is skipped with a warning unless `force_se_adjust=true`. `se_adjust=:auto` runs the
  τ finder ([`estimate_se_adjust`](@ref)) first; its internal BaGoL E-steps use this
  run's partitioning and model settings (not `n_iterations`/`burn_in`) and is not
  supported with `motion=:linear` (throws; pass a numeric `se_adjust`); with
  `keep_se_finder=true` they are recorded in `diagnostics.se_finder.bagol_kwargs`.
  A censored finder result is never applied: pass a
  numeric `se_adjust` (μm), or estimate τ on a subset with `estimate_se_adjust`.
  An uncensored result is applied even if it did not converge, with a progress-line note.
  The finder assumes a start above the root: its default 8 nm suits τ below 8 nm.
  For larger τ (e.g. 16 nm), call `estimate_se_adjust` with `g_start_um=0.03` and pass
  its estimate numerically.
  When the first E-step has `m(g_start) ≥ g_start`, the start was not above the root and
  the run stops with an `ErrorException`: merged close molecules and a larger τ look the
  same there. Measure a τ of 8 nm or more on isolated molecules and pass it as a number. In a
  field too small to tell (the scatter of the localizations is within what their σ give by
  chance) the run warns and goes on with the start, 8 nm, so `:auto` never applies more than
  that. When no group holds two localizations, no correction is applied (a warning).
- `force_se_adjust=false`: Override the already-corrected guard (intentional double-count).

# MCMC Arguments
- `sync_interval=100`: Iterations between global μ/shape updates (at least 1)
- `n_iterations=4000`: Total MCMC iterations
- `burn_in=2000`: Burn-in iterations before recording. `n_iterations - burn_in` must be at
  least 5, since the emitter list is built from one assignment sample every 5 recorded
  iterations; both settings are checked before any work starts (ArgumentError).
- `shape=2.0`: Initial Gamma shape (1=exponential, higher=more peaked). A learned shape stays
  within 0.5 to 50, and a start outside is moved to the nearer end.
- `learn_distribution=true`: Control count distribution learning.
  `true`=learn both μ and shape, `false`=fix both,
  `:mu`=learn μ only (fix shape), `:shape`=learn shape only (fix μ)
- `learn_rho=true`: Learn Poisson-K emitter density ρ independently of μ/shape.
  Partitioned `run_bagol` with the `:ipp` or `:flat` spatial model and Poisson K prior:
  partition i gets the exposure A_i = A_field·n_i/N_all (A_field = bounding box of all
  localizations, n_i = its localizations including overlap copies, N_all = all input
  localizations) in both its spatial area and its Poisson K prior, so they cancel at
  fixed ρ, and ρ ~ Gamma(a + ΣK_i, 1/(b + ΣA_i)) over all active clusters: the emitter
  density.
  The default prior on ρ is Gamma(2, b) with b = 300 σ² (the median σ_x·σ_y of the
  localizations, 0.03 μm² at σ = 10 nm): negligible on fields of many emitters, and large
  enough that one emitter alone is not read as a tiny, dense field.
  For fully fixed hyperparameters, set both `learn_distribution=false` and
  `learn_rho=false`.
- `rho=nothing`: Initial ρ in emitters per unit area. If provided with
  `learn_rho=false`, hold this fixed for Fazel-style fixed-ρ-over-bounding-box
  flat Poisson-K runs. When `nothing` and the target has a Poisson K prior (`:ipp`,
  `:flat`), ρ starts at `N_all/(μ₀·A_field)` (μ₀ = the initial μ) rather than the prior
  mean, so runs that never sync (`sync_interval > n_iterations`) start from a data-scaled
  density.
- `allocation_model=:dm`: `:dm` (Dirichlet-Multinomial), `:decoupled`
  (no partition prior), or `:categorical` (labeled K^(-N) — Fazel-equivalent
  when paired with `spatial_model=:flat` + `k_prior=:none`)
- `spatial_model=:locmix`: `:locmix` (default; localization mixture, normalized per
  partition, so its target depends on how the field is partitioned and dense fields
  are under-counted),
  `:ipp` (inhomogeneous Poisson process, calibrated for dense fields but counting a
  structure alone in its field high when its spots are about 5σ apart; emitters have
  intensity ρ·g(θ), g a fixed pilot intensity shape built once from all localizations at
  bandwidth `intensity_bandwidth`, ρ the global density learned as for `:flat`; the
  target is partition-invariant, docs/math_reference.md §4.6), or `:flat` (uniform)
- `intensity_bandwidth=0.2`: Kernel bandwidth h (μm) of the `:ipp` pilot intensity g
- `k_prior=:auto`: K-prior gating. `:auto` uses spatial-model default
  (Poisson(ρA) under `:ipp` and `:flat`, none under `:locmix`); `:poisson` always
  include (valid with `:ipp` and `:flat`); `:none` always disable
- With `motion=:linear` the motion model's own spatial prior (flat position, Gaussian
  velocity) is used whatever `spatial_model` says; this is logged once.
  `k_prior=:poisson` adds a Poisson K prior to that flat position prior.
- `verbose=true`: Print progress

# Posterior Image
- `posterior_pixel_size=0.001`: Rao-Blackwellized posterior image pixel size in μm (0.0 to disable).
  The image (`diagnostics.posterior_image`, `Float64`) sums over recorded iterations each
  cluster's posterior position density integrated over each pixel; overlap copies between
  METIS pieces count about once, not twice (each cluster weighted by its fraction of core
  localizations; partial overlap bands left a straddling emitter at 1.04-1.07 on average in one simulated test).
  The image is a dense matrix over the field, 8 bytes per pixel (5.0 GB, 4.7 GiB, for a 25 µm × 25 µm field
  at 1 nm, 0.2 GB at 5 nm); each partition's image is stored only where it deposits.
- `posterior_xlim=nothing`: Override x bounds for posterior image
- `posterior_ylim=nothing`: Override y bounds for posterior image

# Hyperpriors (bare keyword entry point; not BaGoLConfig fields)
- `μ_prior_shape=2.0`, `μ_prior_scale=5.0`: Gamma prior for mean count μ
- `shape_prior_shape=2.0`, `shape_prior_scale=1.0`: Gamma prior for count shape
- `ρ_prior_shape=2.0`, `ρ_prior_rate=nothing`: Gamma shape/rate prior for density ρ; the
  rate is an area in μm², and `nothing` sets it to 300 times the median σ_x·σ_y

# Archive
- `archive_path=nothing`: Enable mmap chain archive for post-hoc analysis

# Returns
- `BasicSMLD`: Grouped emitter positions with uncertainties
- `BaGoLDiagnostics`: n_emitters, posterior_k (histogram of the field's total K over recorded
  iterations: `posterior_k[k+1]` iterations with total K = k; clusters weighted by core fraction),
  acceptance_rates, final parameters; `partition_ids[i]` is the partition in which
  localization i is core (a neighbor's overlap copy does not relabel it; 0 for a localization
  that is in none, such as a failed fit)

A localization with an infinite σ_x or σ_y, as fitters mark a failed fit, is left out, and a
warning counts them. Other impossible input is refused (ArgumentError): localizations that carry
a z coordinate, a position that is not finite, a σ that is NaN, zero or negative, or a σ_xy that
makes the covariance invalid. The message gives their count and the first index.

Reproducible: `Random.seed!(s)` before the call fixes the result whatever the number of
threads, since each partition chain draws from its own stream, seeded from one draw of the
caller's random stream.
"""
function run_bagol(
    smld::SMLMData.SMLD;
    # Count model
    μ::Union{Nothing, Float64} = nothing,
    shape::Float64 = 2.0,
    learn_distribution::Union{Bool, Symbol} = true,
    gamma::Union{Nothing, Float64} = nothing,
    learn_rho::Bool = true,
    rho::Union{Nothing, Float64} = nothing,
    # MCMC
    n_iterations::Int = 4000,
    burn_in::Int = 2000,
    sync_interval::Int = 100,
    allocation_model::Symbol = :dm,
    spatial_model::Symbol = :locmix,
    intensity_bandwidth::Float64 = DEFAULT_INTENSITY_BANDWIDTH,
    k_prior::Symbol = :auto,
    n_restricted_scans::Int = 5,
    n_bd_substeps::Int = 5,
    # Per-emitter linear motion (opt-in; :none | :linear). motion_sigma = per-axis
    # end-to-end drift prior SD (μm). Needs per-loc frame spanning the acquisition.
    motion::Symbol = :none,
    motion_sigma::Float64 = 0.002,
    # Partitioning
    partition_sigma::Float64 = 3.0,
    min_partition_size::Int = 0,
    max_partition_size::Int = 1000,
    skip_partition_size::Int = typemax(Int),
    overlap::Union{Float64, Symbol} = :auto,
    bridge_ratio::Float64 = 0.0,
    min_split_size::Int = 3,
    # Reuse: prebuilt precision neighbor graph shared across the τ-finder's E-steps
    # (nothing = build internally per call, unchanged behavior).
    neighbor_graph::Union{Nothing, PrecisionNeighborGraph} = nothing,
    # Uncertainty correction (standalone; leave 0 in the integrated pipeline)
    se_adjust::Union{Real, Tuple, AbstractVector, Symbol} = 0.0,
    force_se_adjust::Bool = false,
    # When se_adjust=:auto, retain the finder's full diagnostics on
    # diagnostics.se_finder so plot_se_adjust can render them (off by default — avoids
    # holding the per-pair arrays when nothing will plot them).
    keep_se_finder::Bool = false,
    # Output
    posterior_pixel_size::Float64 = 0.001,
    posterior_xlim::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    posterior_ylim::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    archive_path::Union{Nothing, String} = nothing,
    progress_file::Union{Nothing, String} = nothing,
    verbose::Bool = true,
    # Hyperpriors (rarely changed)
    μ_prior_shape::Float64 = 2.0,
    μ_prior_scale::Float64 = 5.0,
    shape_prior_shape::Float64 = 2.0,
    shape_prior_scale::Float64 = 1.0,
    ρ_prior_shape::Float64 = 2.0,
    ρ_prior_rate::Union{Nothing, Float64} = nothing,
)
    return _run_bagol_collapsed(smld;
        partition_sigma, min_partition_size, max_partition_size, skip_partition_size,
        overlap, bridge_ratio, min_split_size, neighbor_graph, se_adjust, force_se_adjust,
        keep_se_finder, motion, motion_sigma, sync_interval, n_iterations, burn_in,
        shape, learn_distribution,
        learn_rho, rho,
        posterior_pixel_size, posterior_xlim, posterior_ylim,
        archive_path, progress_file, verbose,
        μ=μ, gamma=gamma, allocation_model=allocation_model,
        spatial_model=spatial_model, intensity_bandwidth=intensity_bandwidth,
        k_prior=k_prior,
        n_restricted_scans=n_restricted_scans,
        n_bd_substeps=n_bd_substeps,
        μ_prior_shape=μ_prior_shape, μ_prior_scale=μ_prior_scale,
        shape_prior_shape=shape_prior_shape, shape_prior_scale=shape_prior_scale,
        ρ_prior_shape=ρ_prior_shape, ρ_prior_rate=ρ_prior_rate)
end

"""
    run_bagol(smld, cfg::BaGoLConfig; posterior_xlim=nothing, posterior_ylim=nothing)

Run BaGoL from a config struct. Runtime-only kwargs (posterior bounds) are separate.
"""
function run_bagol(
    smld::SMLMData.SMLD,
    cfg::BaGoLConfig;
    posterior_xlim::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    posterior_ylim::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    keep_se_finder::Bool = false,
)
    return run_bagol(smld;
        μ=cfg.μ, shape=cfg.shape, learn_distribution=cfg.learn_distribution,
        gamma=cfg.gamma, learn_rho=cfg.learn_rho, rho=cfg.rho,
        n_iterations=cfg.n_iterations, burn_in=cfg.burn_in,
        sync_interval=cfg.sync_interval,
        allocation_model=cfg.allocation_model, spatial_model=cfg.spatial_model,
        intensity_bandwidth=cfg.intensity_bandwidth, k_prior=cfg.k_prior,
        n_restricted_scans=cfg.n_restricted_scans, n_bd_substeps=cfg.n_bd_substeps,
        partition_sigma=cfg.partition_sigma,
        min_partition_size=cfg.min_partition_size,
        max_partition_size=cfg.max_partition_size,
        skip_partition_size=cfg.skip_partition_size,
        overlap=cfg.overlap, bridge_ratio=cfg.bridge_ratio,
        min_split_size=cfg.min_split_size,
        se_adjust=cfg.se_adjust, force_se_adjust=cfg.force_se_adjust,
        keep_se_finder=keep_se_finder,
        motion=cfg.motion, motion_sigma=cfg.motion_sigma,
        posterior_pixel_size=cfg.posterior_pixel_size,
        posterior_xlim=posterior_xlim, posterior_ylim=posterior_ylim,
        archive_path=cfg.archive_path, progress_file=cfg.progress_file,
        verbose=cfg.verbose)
end

# ============================================================================
# Per-cluster overlap masks for hierarchical learning
# ============================================================================

"""
    _compute_cluster_overlap_masks(states, partitions) -> Vector{BitVector}

Compute per-cluster overlap masks for all partitions. Returns masks where
`masks[i][j] = true` iff cluster j in partition i contains NO overlap locs.

Used to exclude overlap-contaminated clusters from hierarchical μ/shape/ρ
learning and from the reported cluster size histogram.
"""
function _compute_cluster_overlap_masks(states, partitions)
    masks = Vector{BitVector}(undef, length(states))
    for i in eachindex(states)
        n_slots = length(states[i].clusters)
        m = trues(n_slots)
        is_ov = partitions[i].is_overlap
        if any(is_ov)
            @inbounds for loc_idx in eachindex(states[i].assignments)
                if is_ov[loc_idx]
                    cj = states[i].assignments[loc_idx]
                    cj > 0 && (m[cj] = false)
                end
            end
        end
        masks[i] = m
    end
    return masks
end

# Motion: put the position at the reference time and its covariance into `e`; returns the
# emitter's velocity record (v̂ μm, per-axis velocity variance μm², number of localizations).
function _set_motion!(e, μ̂, v̂, Σμ, Σv, n)
    e.x = μ̂[1]; e.y = μ̂[2]
    e.σ_x = sqrt(max(Σμ[1,1], 0.0)); e.σ_y = sqrt(max(Σμ[2,2], 0.0)); e.σ_xy = Σμ[1,2]
    if e isa SMLMData.Emitter3DFit
        e.z = μ̂[3]; e.σ_z = sqrt(max(Σμ[3,3], 0.0)); e.σ_xz = Σμ[1,3]; e.σ_yz = Σμ[2,3]
    end
    return (collect(Float64, v̂), [Float64(Σv[d,d]) for d in 1:length(v̂)], n)
end

# ============================================================================
# Collapsed Gibbs sampler dispatch
# ============================================================================

function _run_bagol_collapsed(
    smld::SMLMData.SMLD;
    partition_sigma::Float64 = 3.0,
    min_partition_size::Int = 0,
    max_partition_size::Int = 1000,
    skip_partition_size::Int = typemax(Int),
    overlap::Union{Float64, Symbol} = :auto,
    bridge_ratio::Float64 = 0.0,
    min_split_size::Int = 3,
    neighbor_graph::Union{Nothing, PrecisionNeighborGraph} = nothing,
    se_adjust::Union{Real, Tuple, AbstractVector, Symbol} = 0.0,
    force_se_adjust::Bool = false,
    keep_se_finder::Bool = false,
    motion::Symbol = :none,
    motion_sigma::Float64 = 0.002,
    sync_interval::Int = 100,
    n_iterations::Int = 4000,
    burn_in::Int = 2000,
    shape::Float64 = 2.0,
    learn_distribution::Union{Bool, Symbol} = true,
    learn_rho::Bool = true,
    rho::Union{Nothing, Float64} = nothing,
    posterior_pixel_size::Float64 = 0.001,
    posterior_xlim::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    posterior_ylim::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    archive_path::Union{Nothing, String} = nothing,
    progress_file::Union{Nothing, String} = nothing,
    verbose::Bool = true,
    μ::Union{Nothing, Float64} = nothing,
    gamma::Union{Nothing, Float64} = nothing,
    allocation_model::Symbol = :dm,
    spatial_model::Symbol = :locmix,
    intensity_bandwidth::Float64 = DEFAULT_INTENSITY_BANDWIDTH,
    k_prior::Symbol = :auto,
    n_restricted_scans::Int = 5,
    n_bd_substeps::Int = 5,
    μ_prior_shape::Float64 = 2.0,
    μ_prior_scale::Float64 = 5.0,
    shape_prior_shape::Float64 = 2.0,
    shape_prior_scale::Float64 = 1.0,
    ρ_prior_shape::Float64 = 2.0,
    ρ_prior_rate::Union{Nothing, Float64} = nothing,
    # Internal (τ-finder use): if a Ref is passed, the global per-loc Dahl-consensus
    # assignment is written to it (0 = unassigned / overlap-dup / skipped). Not public API.
    _dahl_out::Union{Nothing, Base.RefValue{Vector{Int}}} = nothing,
)
    # Convert bounds to Float64 (GPU fitters produce Float32 coordinates)
    posterior_xlim = posterior_xlim === nothing ? nothing : (Float64(posterior_xlim[1]), Float64(posterior_xlim[2]))
    posterior_ylim = posterior_ylim === nothing ? nothing : (Float64(posterior_ylim[1]), Float64(posterior_ylim[2]))

    # Chain lengths, checked before the τ finder or any sampling runs: the emitter list needs
    # at least one assignment sample, kept every _MAPN_THIN recorded iterations.
    sync_interval >= 1 ||
        throw(ArgumentError("sync_interval must be at least 1 (got $sync_interval)"))
    n_iterations - max(burn_in, 0) >= _MAPN_THIN || throw(ArgumentError(
        "n_iterations - burn_in must be at least $_MAPN_THIN: the emitter list is built from " *
        "one assignment sample every $_MAPN_THIN recorded iterations " *
        "(got n_iterations=$n_iterations, burn_in=$burn_in)"))

    # Validate learn_distribution
    if learn_distribution isa Symbol && learn_distribution ∉ (:mu, :shape)
        throw(ArgumentError("learn_distribution must be true, false, :mu, or :shape (got :$learn_distribution)"))
    end
    _learn_mu = learn_distribution === true || learn_distribution === :mu
    _learn_shape = learn_distribution === true || learn_distribution === :shape
    _learn_shape && (shape = clamp(shape, _SHAPE_RANGE...))
    if rho !== nothing && rho <= 0.0
        throw(ArgumentError("rho must be positive when provided (got $rho)"))
    end

    _require_2d(smld.emitters, "run_bagol")
    # Failed fits are left out here, so everything below sees the other rows only; what is given
    # or returned per localization keeps the rows of the input.
    n_input = length(smld.emitters)
    kept_rows = _rows_without_failed_fits(smld.emitters, "run_bagol")
    if kept_rows !== nothing
        smld = _smld_rows(smld, kept_rows)
        if !(se_adjust isa Symbol)
            τx, τy = _resolve_tau(se_adjust, n_input)
            se_adjust = (τx[kept_rows], τy[kept_rows])
        end
    end
    locs = smld.emitters
    camera = smld.camera
    _require_valid_fits(locs, "run_bagol"; zero_sigma=true)

    # Progress logging: write directly to file (bypasses stdout buffering)
    _t_start = time()
    function _log_progress(msg::String)
        if progress_file !== nothing
            open(progress_file, "a") do io
                elapsed = round(time() - _t_start, digits=1)
                println(io, "[$(elapsed)s] $msg")
            end
        end
        verbose && println(msg)
    end

    # Independent-error correction (standalone path). No-op when se_adjust=0 or
    # the SMLD is already σ-corrected upstream (apply-once guard).
    _se_md = hasproperty(smld, :metadata) ? smld.metadata : Dict{String,Any}()
    # se_adjust=:auto → run the finder and use its τ̂, or what `_auto_se_adjust_from_finder` decides.
    # Skipped for an already σ-corrected SMLD (the finder requires raw σ), leaving τ=0.
    # se_finder: the full finder NamedTuple, retained only under :auto + keep_se_finder
    # (so plot_se_adjust can render it). nothing for explicit/zero τ or a σ-corrected SMLD.
    _se_finder = nothing
    if se_adjust === :auto
        if get(_se_md, "sigma_corrected", false) === true
            se_adjust = 0.0
        else
            motion === :linear && throw(ArgumentError(
                "se_adjust=:auto is not supported with motion=:linear: " *
                "the τ finder's distance " *
                "statistic does not model drift and would attribute motion " *
                "to localization error. " *
                "Pass a numeric se_adjust (μm) instead."))
            _log_progress("se_adjust=:auto — running estimate_se_adjust finder...")
            # The finder's E-steps run BaGoL with the run's partitioning and model settings
            # (not n_iterations/burn_in — the finder keeps its own validated chain length —
            # nor output/IO settings). Visible afterwards as
            # diagnostics.se_finder.bagol_kwargs.
            _fres = estimate_se_adjust(smld; return_diagnostics = keep_se_finder,
                n_boot = keep_se_finder ? 200 : 0,      # nothing else reads the interval
                partition_sigma, min_partition_size, max_partition_size,
                skip_partition_size,
                overlap, bridge_ratio, min_split_size, spatial_model, intensity_bandwidth,
                allocation_model, k_prior, gamma, μ, shape,
                learn_distribution, learn_rho, rho, sync_interval,
                n_restricted_scans, n_bd_substeps,
                μ_prior_shape, μ_prior_scale, shape_prior_shape, shape_prior_scale,
                ρ_prior_shape, ρ_prior_rate)
            se_adjust = _auto_se_adjust_from_finder(_fres)
            keep_se_finder && (_se_finder = _fres)
            _finder_status = !_fres.converged ? "; not converged" : ""
            _log_progress("  se_adjust=:auto: $(round(1000 * se_adjust, digits=2)) nm$(_finder_status)")
        end
    end
    locs, _se_tau, _se_msg = _maybe_apply_se_adjust(locs, _se_md, se_adjust, force_se_adjust)
    _se_tau !== nothing && _log_progress(_se_msg)
    _require_valid_fits(locs, "run_bagol")       # σ = 0 passes only if se_adjust made it positive

    ρ_rate = isempty(locs) ? 1.0 : _rho_prior_rate(ρ_prior_rate, locs)

    # Unpadded analyzed box, shared by field exposures and the pilot map.
    _field_box = field_box(locs)
    _n_all = length(locs)

    _log_progress("Partitioning $(length(locs)) localizations (partition_sigma=$partition_sigma)...")

    partitions, skipped = partition_locs(locs; partition_sigma, min_size=min_partition_size,
                                          max_size=max_partition_size,
                                          skip_size=skip_partition_size,
                                          overlap, bridge_ratio, min_split_size,
                                          neighbor_graph)

    _log_progress("  Created $(length(partitions)) partitions")
    if !isempty(skipped)
        n_skipped = sum(length(p.locs) for p in skipped)
        _log_progress("  Skipped $(length(skipped)) oversized clusters ($n_skipped locs)")
    end

    if isempty(partitions)
        @warn "No valid partitions"
        _initial_ρ = _initial_rho(rho, false, length(locs),
            something(μ, μ_prior_shape * μ_prior_scale), 0.0, ρ_prior_shape, ρ_rate)
        empty_smld = SMLMData.BasicSMLD(SMLMData.Emitter2DFit{Float64}[], camera, 1, 1)
        empty_diag = BaGoLDiagnostics(0, Int[], Dict{Symbol,Float64}(), 0.0, shape, _initial_ρ, 0, Int[], Int[], Int[], nothing, _se_tau,
            (; iters=Int[], K=Int[], mu=Float64[], shape=Float64[], rho=Float64[], burn_in=0), _se_finder, nothing, Float64[])
        return empty_smld, empty_diag
    end

    pieces = filter(p -> p.parent_id > 0, partitions)
    if !isempty(pieces) && _dahl_out === nothing
        per_spot = _locs_per_spot(pieces)
        if max_partition_size < _MIN_SPOTS_PER_PIECE * per_spot
            @warn "run_bagol cut dense regions into pieces of at most $max_partition_size " *
                  "localizations, and an emitter there has up to about " *
                  "$(round(Int, per_spot)). Emitters on the cuts can be counted twice: " *
                  "consider max_partition_size = " *
                  "$(ceil(Int, _ADVISED_SPOTS_PER_PIECE * per_spot / 500) * 500)."
        end
    end

    n_overlap_locs = sum(count(p.is_overlap) for p in partitions)

    n_partitions = length(partitions)

    # Flat / IPP + Poisson K prior: partition i gets the area share A_field·n_i/N_all (n_i
    # counts overlap copies) in BOTH its spatial area and its Poisson prior, so they still
    # cancel at fixed ρ (clustering target unchanged) and ΣA_i is the exposure of the pooled
    # ρ update.
    _wants_field = spatial_model in (:flat, :ipp) && motion === :none && k_prior !== :none
    if _wants_field && _field_box === nothing
        @warn "run_bagol: localizations have zero spatial extent; " *
              "learned ρ uses the summed partition areas"
    end
    _use_field_area = _wants_field && _field_box !== nothing
    motion === :linear && _log_progress(
        "motion=:linear uses the motion model's own spatial prior " *
        "(flat position + velocity); spatial_model=:$spatial_model is not applied")

    # Allocation model
    allocation_model in (:dm, :decoupled, :categorical) ||
        throw(ArgumentError("allocation_model must be :dm, :decoupled, or :categorical"))
    am = if allocation_model === :dm
        DMAllocation(gamma)
    elseif allocation_model === :decoupled
        DecoupledAllocation()
    else
        CategoricalAllocation()
    end

    spatial_model_sym = spatial_model
    spatial_model_sym in (:ipp, :locmix, :flat) ||
        throw(ArgumentError("spatial_model must be :ipp, :locmix or :flat"))
    motion in (:none, :linear) ||
        throw(ArgumentError("motion must be :none or :linear (got :$motion)"))
    # Global time reference for the linear-motion model — shared across partitions so μ
    # means "position at a common reference time" and v is end-to-end drift over the run.
    _motion_t0 = 0.0; _motion_span = 1.0
    if motion === :linear
        _mf = Float64[Float64(l.frame) for l in locs]
        _mfmin, _mfmax = extrema(_mf)
        _motion_t0 = (_mfmin + _mfmax) / 2
        _motion_span = max(_mfmax - _mfmin, 1.0)
    end

    k_prior in (:auto, :poisson, :none) ||
        throw(ArgumentError("k_prior must be :auto, :poisson, or :none (got :$k_prior)"))

    # Hyperprior config
    config_nt = (μ_prior_shape=μ_prior_shape, μ_prior_scale=μ_prior_scale,
                 shape_prior_shape=shape_prior_shape, shape_prior_scale=shape_prior_scale,
                 ρ_prior_shape=ρ_prior_shape, ρ_prior_rate=ρ_rate,
                 allocation_model=allocation_model, gamma=gamma)

    # Initialize collapsed states and accumulators per partition
    # Use concrete parametric type for the state vector
    _sp_type = motion === :linear ? _motion_sp_type(eltype(locs)) :
               (spatial_model_sym === :locmix ? LocmixSpatial :
                spatial_model_sym === :ipp ? IntensitySpatial : FlatSpatial)
    _am_type = if allocation_model === :dm
        DMAllocation
    elseif allocation_model === :decoupled
        DecoupledAllocation
    else
        CategoricalAllocation
    end
    states = Vector{CollapsedState{_sp_type, _am_type}}(undef, n_partitions)
    partition_accumulators = Vector{Vector{AbstractAccumulator}}(undef, n_partitions)
    count_bufs = Vector{_CoreCountBuffer}(undef, n_partitions)
    partition_samples = Vector{PartitionSamples}(undef, n_partitions)
    partition_psms = Vector{PSMAccumulator}(undef, n_partitions)

    # Full-field posterior image grid (user bounds or the data bounds). Every partition's
    # image is built on this grid's pixel lattice, so the merge places pixels exactly.
    xlim_final = posterior_xlim
    ylim_final = posterior_ylim
    if posterior_pixel_size > 0.0 && (xlim_final === nothing || ylim_final === nothing)
        pad = 3 * median([mean_sigma(loc) for loc in locs])
        motion === :linear && (pad += _motion_reach(motion_sigma))
        if xlim_final === nothing
            all_x = [loc.x for loc in locs]
            xlim_final = (Float64(minimum(all_x) - pad), Float64(maximum(all_x) + pad))
        end
        if ylim_final === nothing
            all_y = [loc.y for loc in locs]
            ylim_final = (Float64(minimum(all_y) - pad), Float64(maximum(all_y) + pad))
        end
    end

    # Validate k_prior compatibility with spatial model BEFORE the @spawn
    # loop — otherwise the ArgumentError gets wrapped in CompositeException
    # and is hard to surface cleanly to callers.
    if k_prior === :poisson && !(spatial_model_sym in (:flat, :ipp))
        throw(ArgumentError("k_prior=:poisson is only valid with " *
                "spatial_model=:flat or :ipp " *
                "(the prior is the flat-area-cancelled form). " *
                "Got spatial_model=:$spatial_model_sym"))
    end

    # IPP: ONE global pilot intensity map from all localizations (after se_adjust, before
    # the partitions are used), shared read-only by every partition. Normalized over the
    # unpadded bounding box (A_field); when that is degenerate (or no field exposure is
    # used) over the padded box of all localizations, with the per-partition padded areas.
    _ipp_map = if spatial_model_sym === :ipp && motion === :none
        _box = _use_field_area ? _field_box : UniformSpatialPrior(locs)
        _log_progress("Building the :ipp pilot intensity map " *
                      "(bandwidth $(intensity_bandwidth) μm)...")
        build_intensity_map(locs, _box; bandwidth = intensity_bandwidth)
    else
        nothing
    end

    # Random streams: one per partition chain, seeded from one draw of the caller's stream and
    # installed in whichever task runs that chain (_with_rng). A spawned task's own stream
    # depends on how many tasks its parent has spawned since Random.seed!, so without this the
    # result changed with the thread count and with any task spawned before the call. The
    # global hyperparameter updates run on the calling task and draw from the caller's stream,
    # which spawning does not advance. The setup and MAP-N tasks run on the partition's stream
    # too, so a random step added there would keep the result fixed by the seed.
    _master_rng = Xoshiro(rand(UInt64))
    part_rngs = [Xoshiro(rand(_master_rng, UInt64)) for _ in 1:n_partitions]

    @sync for i in 1:n_partitions
        Threads.@spawn _with_rng(part_rngs[i]) do
            p_locs = partitions[i].locs
            sp = if motion === :linear
                motion_spatial(p_locs, motion_sigma,
                               log(area(UniformSpatialPrior(p_locs))), _motion_t0, _motion_span)
            elseif spatial_model_sym === :locmix
                LocmixSpatial(p_locs)
            else
                if spatial_model_sym === :ipp && _use_field_area
                    IntensitySpatial(_ipp_map, length(p_locs))
                else
                    A = _use_field_area ?
                        exposure(_field_box, length(p_locs), _n_all) :
                        area(UniformSpatialPrior(p_locs))
                    spatial_model_sym === :ipp ?
                        IntensitySpatial(log(A), _ipp_map) : FlatSpatial(log(A))
                end
            end
            # Resolve k_prior into a concrete bool for this partition.
            # (Compatibility check already done outside the @spawn block.)
            use_kprior_i = if k_prior === :poisson
                true
            elseif k_prior === :none
                false
            else
                _uses_poisson_k_prior(sp)
            end
            states[i] = initialize_collapsed_state(p_locs, sp, am;
                use_poisson_k_prior=use_kprior_i)

            # Per-partition accumulators
            accs = AbstractAccumulator[]
            # one slot per iteration of a sync block (a run shorter than one block needs fewer)
            count_buf = _CoreCountBuffer(partitions[i].is_overlap, min(sync_interval, n_iterations))
            push!(accs, count_buf)
            count_bufs[i] = count_buf

            ps_acc = PartitionSamples(thin=_MAPN_THIN)
            push!(accs, ps_acc)
            partition_samples[i] = ps_acc

            psm_acc = PSMAccumulator()
            push!(accs, psm_acc)
            partition_psms[i] = psm_acc

            if posterior_pixel_size > 0.0
                # Each partition gets a local posterior image, auto-sized from its locs on
                # the full-field pixel lattice and stored as tiles where deposits land (a
                # sprawling partition's bounding box can be most of the field), merged into
                # the full-field image after sampling. Clusters are weighted by their core
                # fraction so overlap copies of a neighbor's localizations are not rendered twice.
                push!(accs, _TiledPosteriorImage(pixel_size=posterior_pixel_size,
                                                 is_overlap=partitions[i].is_overlap,
                                                 origin=(xlim_final[1], ylim_final[1])))
            end

            partition_accumulators[i] = accs
        end
    end

    # Global μ, shape, ρ (shared across partitions)
    # Direct μ kwarg takes precedence over hyperprior product
    μ = μ !== nothing ? Float64(μ) : μ_prior_shape * μ_prior_scale
    _learn_mu && (μ = clamp(μ, _MU_RANGE...))
    current_shape = shape

    # Per-partition areas (for conjugate ρ update)
    partition_areas = [spatial_area(states[i].spatial) for i in 1:n_partitions]

    # No explicit rho and a Poisson-K target: start ρ at the data-scaled density
    # N/(μ₀·A) = Σn_i/(μ₀·ΣA_i) (= N_all/(μ₀·A_field) with field exposures) rather than the
    # prior mean, so runs that never sync start from a sensible density.
    use_data_start = _uses_poisson_k_prior(states[1]) &&
                     _data_scaled_rho_start(states[1].spatial)
    ρ = _initial_rho(rho, use_data_start, sum(length(p.locs) for p in partitions),
                     μ, sum(partition_areas), ρ_prior_shape, ρ_rate)

    # Log cluster-level overlap stats (now that states exist)
    if n_overlap_locs > 0
        init_masks = _compute_cluster_overlap_masks(states, partitions)
        n_total_clusters = sum(s.n_active for s in states)
        n_excluded = sum(count(j -> states[i].active[j] && !init_masks[i][j],
                               eachindex(states[i].active))
                         for (i, _) in enumerate(states))
        _log_progress("  Overlap filtering: $n_excluded/$n_total_clusters clusters excluded ($n_overlap_locs overlap locs)")
    end

    # Initialize archive if requested
    archive = nothing
    if archive_path !== nothing
        archive = BaGoLArchive(archive_path, n_partitions,
                               [length(p.locs) for p in partitions];
                               spatial_model =
                                   motion === :linear ? :motion : spatial_model_sym)
    end

    # Synchronized outer loop
    n_outer = div(n_iterations, sync_interval)
    iter_counters = zeros(Int, n_partitions)

    # Per-partition timing (cumulative nanoseconds per partition)
    partition_times_ns = zeros(UInt64, n_partitions)

    # Per-partition acceptance tracking
    _zero() = (0, 0)
    partition_acceptance = [Dict{Symbol, Tuple{Int, Int}}(
        :gibbs_sweep => _zero(), :split => _zero(), :merge => _zero(),
        :birth => _zero(), :death => _zero()
    ) for _ in 1:n_partitions]

    # Convergence trace — global K + learned hyperparams recorded at each sync (resolution = sync_interval)
    trace_iters = Int[]; trace_K = Int[]; trace_mu = Float64[]; trace_shape = Float64[]; trace_rho = Float64[]
    # posterior_k: field_k_counts[k+1] = recorded iterations whose field total K (summed over
    # partitions, each cluster weighted by its core fraction) rounds to k
    field_k_counts = Int[]
    field_k_trace = Float64[]          # the unrounded total at each recorded iteration
    # Adaptive MH proposal scales for the hyperparameters (tuned during burn-in, then frozen)
    mu_scale = 0.3; shape_scale = 0.3

    for outer in 1:n_outer
        @sync for i in 1:n_partitions
            Threads.@spawn begin
                t0 = time_ns()
                iter_counters[i] = _with_rng(part_rngs[i]) do
                    run_collapsed_iterations!(
                        states[i], partitions[i].locs, sync_interval,
                        μ, current_shape, ρ,
                        partition_accumulators[i], burn_in, iter_counters[i];
                        acceptance=partition_acceptance[i],
                        n_restricted_scans=n_restricted_scans,
                        n_bd_substeps=n_bd_substeps
                    )
                end
                partition_times_ns[i] += time_ns() - t0
            end
        end
        _record_field_k!(field_k_counts, field_k_trace, count_bufs,
                         (outer - 1) * sync_interval + 1, outer * sync_interval, burn_in)

        # Write archive samples if past burn-in
        if archive !== nothing && (outer * sync_interval) > burn_in
            for i in 1:n_partitions
                write_sample!(archive, i, states[i], μ, current_shape)
            end
        end

        # Per-cluster overlap masks (recomputed each sync — assignments change during MCMC)
        cluster_masks = _compute_cluster_overlap_masks(states, partitions)

        # Global hierarchical updates — exclude clusters containing overlap locs
        # to prevent overlap inflation from biasing learned μ/shape/ρ
        _adapt_hyper = (outer * sync_interval) ≤ burn_in   # tune the MH proposal scale during burn-in only
        if _learn_mu
            μ, mu_scale = _update_mu_collapsed_global!(states, μ, current_shape, config_nt, mu_scale;
                                              cluster_masks=cluster_masks, adapt=_adapt_hyper)
        end
        if _learn_shape
            current_shape, shape_scale = _update_shape_collapsed_global!(states, μ, current_shape, config_nt,
                                                             shape_scale; cluster_masks=cluster_masks, adapt=_adapt_hyper)
        end
        # Conjugate ρ update — gated independently by learn_rho and by whether
        # the target actually uses a Poisson(ρA) K prior. Partitions share
        # spatial-model type within a run, so it's enough to check the first state.
        ρ = if learn_rho && !isempty(states) && _uses_poisson_k_prior(states[1])
            # no overlap masks: the Poisson priors cover every partition
            _update_rho_collapsed_global!(states, partition_areas, config_nt)
        else
            ρ
        end

        total_K = _field_k(states, partitions, count_bufs)
        shape_str = _learn_shape ? ", shape=$(round(current_shape, digits=2))" : ""
        iter_done = outer * sync_interval
        _log_progress("Sync $outer/$n_outer (iter $iter_done): K=$total_K, μ=$(round(μ, digits=2))$shape_str" *
                      (_uses_poisson_k_prior(states[1]) ? ", ρ=$(round(ρ, digits=4))" : ""))
        push!(trace_iters, iter_done); push!(trace_K, total_K); push!(trace_mu, μ)
        push!(trace_shape, current_shape); push!(trace_rho, _reported_rho(states[1], ρ))
    end

    # Run remaining iterations
    remaining = n_iterations - n_outer * sync_interval
    if remaining > 0
        @sync for i in 1:n_partitions
            Threads.@spawn begin
                iter_counters[i] = _with_rng(part_rngs[i]) do
                    run_collapsed_iterations!(
                        states[i], partitions[i].locs, remaining,
                        μ, current_shape, ρ,
                        partition_accumulators[i], burn_in, iter_counters[i];
                        acceptance=partition_acceptance[i],
                        n_restricted_scans=n_restricted_scans,
                        n_bd_substeps=n_bd_substeps
                    )
                end
            end
        end
        _record_field_k!(field_k_counts, field_k_trace, count_bufs,
                         n_outer * sync_interval + 1, n_iterations, burn_in)
    end

    # Final trace point at n_iterations (after the remaining partial-sync iterations)
    if remaining > 0
        push!(trace_iters, n_iterations); push!(trace_K, _field_k(states, partitions, count_bufs))
        push!(trace_mu, μ); push!(trace_shape, current_shape); push!(trace_rho, _reported_rho(states[1], ρ))
    end

    _log_progress("MCMC complete. Extracting MAP-N emitters ($n_partitions partitions, threaded)...")

    # Extract emitters via MAP-N from stored assignment samples (threaded)
    sigmas = [mean_sigma(loc) for loc in locs]
    # Scale margin with partition_sigma: partition gap ≈ partition_sigma*(σ_i+σ_j), so an emitter
    # can only be found twice within ~partition_sigma*σ of a boundary
    boundary_margin = partition_sigma * median(sigmas)

    # Per-partition results (filled in parallel, largest-first for load balance)
    partition_found = Vector{Vector{PartitionEstimate}}(undef, n_partitions)
    partition_dahl = Vector{Vector{Int}}(undef, n_partitions)  # per-loc Dahl labels (τ-finder)
    # Per-emitter motion records (v̂ μm, per-axis velocity variance μm², member count n),
    # aligned with partition_found — motion only.
    _MotionRec = Tuple{Vector{Float64}, Vector{Float64}, Int}
    partition_velocities = [_MotionRec[] for _ in 1:n_partitions]

    # Sort by partition size descending so large (expensive) partitions start first.
    # Use @spawn (dynamic scheduling) for better load balance across heavy-tailed sizes.
    pid_order = sortperm([length(p.locs) for p in partitions], rev=true)

    # Per-localization partition: the one in which the localization is core; a neighbor's
    # overlap copy does not change it
    loc_partition_ids = zeros(Int, length(locs))
    for pid in 1:n_partitions
        p = partitions[pid]
        for (j, idx) in enumerate(p.original_indices)
            p.is_overlap[j] || (loc_partition_ids[idx] = pid)
        end
    end

    mapn_done = Threads.Atomic{Int}(0)
    mapn_log_interval = max(1, n_partitions ÷ 20)  # ~20 log lines total
    mapn_t0 = time()

    @sync for pid in pid_order
        Threads.@spawn _with_rng(part_rngs[pid]) do
            foreach(_finish!, partition_accumulators[pid])
            partition = partitions[pid]
            ps_acc = partition_samples[pid]
            psm_acc = partition_psms[pid]
            samples = accumulator_result(ps_acc)
            # Dahl+overlap MAP-N: Dahl consensus partition + overlap Hungarian matching
            psm_result = accumulator_result(psm_acc)
            psm = psm_result.psm
            _, _, _, dahl_assignments = estimate_dahl(samples, partition.locs, psm)
            partition_dahl[pid] = dahl_assignments    # capture before samples are cleared (τ-finder)
            emitters_i, _ = estimate_mapn_overlap(samples, partition.locs, dahl_assignments)
            if motion === :linear
                # Per-emitter motion posterior, aligned with emitters_i (both ordered by
                # sorted unique Dahl label). Report μ̂(t0) as the emitter position and carry
                # v̂ alongside so it flows through the same merge at the cuts.
                mep = motion_emitter_params(states[pid]._loc_precs, states[pid].spatial.Λv, dahl_assignments)
                vel_i = Vector{_MotionRec}(undef, length(emitters_i))
                if length(mep) == length(emitters_i)
                    for (ki, (μ̂, v̂, Σμ, Σv, n)) in enumerate(mep)
                        vel_i[ki] = _set_motion!(emitters_i[ki], μ̂, v̂, Σμ, Σv, n)
                    end
                else
                    # rare estimate_mapn_overlap fallback (count mismatch): keep static
                    # positions, mark velocities missing — kept aligned, filtered in aggregation.
                    for ki in eachindex(emitters_i); vel_i[ki] = ([NaN, NaN], [NaN, NaN], 0); end
                end
                partition_velocities[pid] = vel_i
            end
            if isempty(emitters_i)
                k_dahl = length(unique(dahl_assignments))
                error("Partition $pid ($(length(partition.locs)) locs): estimate_mapn_overlap returned " *
                      "0 emitters from $(length(samples)) samples (k_dahl=$k_dahl).")
            end
            partition_found[pid] = partition_estimates(emitters_i, dahl_assignments, partition,
                                                       pid, boundary_margin, loc_partition_ids)
            # Free sample/PSM memory after extraction (large for big partitions)
            partition_samples[pid] = PartitionSamples(thin=typemax(Int))
            partition_psms[pid] = PSMAccumulator()

            # Progress logging for MAP-N extraction
            n_done = Threads.atomic_add!(mapn_done, 1) + 1
            if n_done % mapn_log_interval == 0 || n_done == n_partitions
                pct = round(100 * n_done / n_partitions, digits=0)
                dt = round(time() - mapn_t0, digits=1)
                _log_progress("  MAP-N: $n_done/$n_partitions ($(Int(pct))%) in $(dt)s [pid=$pid, N=$(length(partition.locs))]")
            end
        end
    end

    # Internal: expose the global per-loc Dahl-consensus assignment for the τ finder
    # (estimate_se_adjust grouping=:dahl). Each loc is labeled once from its CORE
    # partition (overlap-dup rows skipped); labels are offset per partition for global
    # uniqueness. A molecule split across partitions becomes two sub-groups (loses
    # cross-boundary pairs, never contaminates) — the accepted boundary nuance.
    if _dahl_out !== nothing
        global_labels = zeros(Int, length(locs))
        offset = 0
        for pid in 1:n_partitions
            da = partition_dahl[pid]
            oi = partitions[pid].original_indices
            ov = partitions[pid].is_overlap
            for j in eachindex(da)
                ov[j] && continue
                global_labels[oi[j]] = offset + da[j]
            end
            offset += isempty(da) ? 0 : maximum(da)
        end
        _dahl_out[] = global_labels
    end

    # One list for the field. Each emitter is reported by the partition in which most of its
    # localizations are core; emitters that this rule reports twice, or not at all, near a cut are
    # computed again from the localizations of all their estimates (combine_partitions).
    estimates = reduce(vcat, partition_found)
    velocities = motion === :linear ? reduce(vcat, partition_velocities) : _MotionRec[]
    merged_emitters = SMLMData.Emitter2DFit{Float64}[]
    final_velocities = _MotionRec[]
    n_merged = 0
    partition_k = zeros(Int, n_partitions)               # emitters of the list by partition
    for (i, members) in combine_partitions(estimates, partitions, boundary_margin)
        emitter = estimates[i].emitter
        partition_k[isempty(members) ? estimates[i].partition : emitter_home(members, loc_partition_ids)] += 1
        if !isempty(members)
            n_merged += 1
            emitter = emitter_from_members(locs, members, emitter.id)
        end
        if motion === :linear
            velocity = velocities[i]
            if !isempty(members)
                sp = states[1].spatial
                precisions = precompute_loc_precisions(locs[members], sp)
                params = only(motion_emitter_params(precisions, sp.Λv, ones(Int, length(members))))
                velocity = _set_motion!(emitter, params...)
            end
            push!(final_velocities, velocity)
        end
        push!(merged_emitters, emitter)
    end
    _log_progress("  $(length(estimates)) estimates in $n_partitions partitions → " *
                  "$(length(merged_emitters)) emitters ($n_merged merged at cuts)")

    # posterior_k: the field's total K per recorded iteration (recorded after each sync block)
    posterior_k = field_k_counts

    # Merge posterior images if requested
    post_img = nothing
    if posterior_pixel_size > 0.0
        # Full-field image on the grid fixed before sampling (xlim_final/ylim_final); the
        # partition images share its pixel lattice, so the merge adds pixels in place.
        merged_post = PosteriorImage(pixel_size=posterior_pixel_size,
                                      xlim=xlim_final, ylim=ylim_final)
        for accs in partition_accumulators
            for acc in accs
                if acc isa _TiledPosteriorImage
                    accumulator_merge!(merged_post, acc)
                end
            end
        end
        pi_result = accumulator_result(merged_post)
        post_img = (image=pi_result.image, edges_x=pi_result.edges_x,
                   edges_y=pi_result.edges_y, pixel_size=pi_result.pixel_size)
        _log_progress("  Posterior image merged ($(size(pi_result.image,1))×$(size(pi_result.image,2)) px)")
    end

    # Aggregate acceptance rates across all partitions
    acceptance_totals = Dict{Symbol, Tuple{Int, Int}}()
    for pa in partition_acceptance
        for (move, (acc, tot)) in pa
            prev = get(acceptance_totals, move, (0, 0))
            acceptance_totals[move] = (prev[1] + acc, prev[2] + tot)
        end
    end
    acceptance_rates = Dict{Symbol, Float64}()
    for (move, (acc, tot)) in acceptance_totals
        acceptance_rates[move] = tot > 0 ? acc / tot : 0.0
    end

    # Pool cluster sizes from clusters without overlap locs (consistent with hierarchical learner)
    final_cluster_masks = _compute_cluster_overlap_masks(states, partitions)
    cluster_sizes = Int[]
    for (i, s) in enumerate(states)
        for (j, cs) in enumerate(s.clusters)
            s.active[j] || continue
            final_cluster_masks[i][j] || continue  # skip clusters with overlap locs
            push!(cluster_sizes, Int(cs.n))
        end
    end

    # Aggregate recovered per-emitter velocities for the motion diagnostics output.
    # final_velocities is aligned with merged_emitters;
    # drop the rare NaN-placeholder rows from the estimate_mapn_overlap fallback.
    _motion_diag = nothing
    if motion === :linear
        Dm = feature_dim(eltype(locs))
        allv = [t for t in final_velocities if all(isfinite, t[1])]
        if isempty(allv)
            _motion_diag = (; velocities = zeros(0, Dm), velocity_var = zeros(0, Dm), n = Int[],
                            axis_mean = Float64[], axis_std = Float64[])
        else
            V  = permutedims(reduce(hcat, [t[1] for t in allv]))     # N×D velocities (μm)
            VV = permutedims(reduce(hcat, [t[2] for t in allv]))     # N×D velocity variances (μm²)
            ns = Int[t[3] for t in allv]
            am  = vec(Statistics.mean(V, dims = 1))
            asd = size(V, 1) >= 2 ? vec(Statistics.std(V, dims = 1)) : zeros(Dm)
            _motion_diag = (; velocities = V, velocity_var = VV, n = ns, axis_mean = am, axis_std = asd)
            _log_progress("  Motion: recovered drift mean±std per axis (nm) = " *
                          join(["$(round(1000*am[d],digits=2))±$(round(1000*asd[d],digits=2))" for d in eachindex(am)], ", "))
        end
    end

    input_partition_ids = loc_partition_ids
    if kept_rows !== nothing
        input_partition_ids = zeros(Int, n_input)            # 0 for the failed fits
        input_partition_ids[kept_rows] = loc_partition_ids
    end

    # Build diagnostics
    diagnostics = BaGoLDiagnostics(
        length(merged_emitters), posterior_k, acceptance_rates,
        μ, current_shape, _reported_rho(states[1], ρ), n_partitions, cluster_sizes, partition_k,
        input_partition_ids, post_img, _se_tau,
        (; iters=trace_iters, K=trace_K, mu=trace_mu, shape=trace_shape, rho=trace_rho, burn_in=burn_in),
        _se_finder, _motion_diag, field_k_trace
    )
    result_smld = SMLMData.BasicSMLD(merged_emitters, camera, 1, 1)

    # Per-partition timing summary
    partition_sizes = [length(p.locs) for p in partitions]
    partition_secs = partition_times_ns ./ 1e9
    sort_idx = sortperm(partition_secs; rev=true)
    total_cpu_s = sum(partition_secs)
    _log_progress("  Partition timing: $(round(total_cpu_s, digits=1))s total CPU, " *
                  "$(round(maximum(partition_secs), digits=1))s slowest, " *
                  "$(round(median(partition_secs), digits=3))s median")
    # Top 10 slowest partitions
    n_show = min(10, n_partitions)
    for rank in 1:n_show
        i = sort_idx[rank]
        _log_progress("    #$rank: pid=$i, N=$(partition_sizes[i]), " *
                      "$(round(partition_secs[i], digits=2))s " *
                      "($(round(partition_secs[i]/total_cpu_s*100, digits=1))% of CPU)")
    end

    _log_progress("Done: $(length(merged_emitters)) emitters from $(length(locs)) localizations")

    # Close archive
    if archive !== nothing
        close(archive)
    end

    return result_smld, diagnostics
end

"""
    run_bagol(locs::Vector{<:AbstractEmitter}; camera, kwargs...) -> (BasicSMLD, BaGoLDiagnostics)

Run BaGoL on a vector of localizations. Requires camera argument.

See `run_bagol(smld::SMLD; ...)` for full documentation.
"""
function run_bagol(
    locs::Vector{<:SMLMData.AbstractEmitter};
    camera::SMLMData.AbstractCamera,
    kwargs...
)
    # Wrap in SMLD and dispatch
    smld = SMLMData.BasicSMLD(locs, camera, 1, 1)
    return run_bagol(smld; kwargs...)
end

# Keep partition dispatch for internal use
run_bagol(p::Partition; camera::SMLMData.AbstractCamera, kwargs...) =
    run_bagol(p.locs; camera=camera, kwargs...)
