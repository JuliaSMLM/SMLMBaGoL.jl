# Core types for BaGoL

# ============================================================================
# Diagnostics (must come before BaGoLResult which references it)
# ============================================================================

"""
Diagnostics from BaGoL analysis for QC and visualization.
"""
struct BaGoLDiagnostics
    n_emitters::Int
    posterior_k::Vector{Int}    # posterior_k[k+1] = recorded iterations whose field total K was k
    acceptance_rates::Dict{Symbol, Float64}
    final_μ::Float64
    final_shape::Float64
    final_ρ::Float64            # emitter density (emitters per μm²); NaN when the target has none (:locmix)
    n_partitions::Int  # 1 for non-partitioned runs
    cluster_sizes::Vector{Int}  # active cluster sizes from final state (what Gamma was fit to)
    partition_k::Vector{Int}    # emitters returned per partition (sums to n_emitters)
    partition_ids::Vector{Int}  # partition in which each localization is core (0 = unassigned, such as a failed fit)
    # Σ over recorded iterations of each cluster's posterior density integrated over each pixel
    # (emitters per pixel; ÷ (n_iterations − burn_in) for the expected count per pixel)
    posterior_image::Union{Nothing, NamedTuple{(:image, :edges_x, :edges_y, :pixel_size), Tuple{Matrix{Float64}, Vector{Float64}, Vector{Float64}, Float64}}}
    se_adjust::Union{Nothing, Tuple{Float64, Float64}}  # applied (τx, τy) in μm (quadrature σ-inflation), or nothing
    # Per-sync MCMC convergence trace (field total K, clusters weighted by core fraction, + learned
    # hyperparams vs iteration).
    # Resolution = sync_interval; empty for the 0/1-2-loc fallback. For burn-in/mixing
    # assessment plot it (BaGoLMakieExt convergence panel) — a still-trending K ⇒ still in burn-in.
    convergence_trace::@NamedTuple{iters::Vector{Int}, K::Vector{Int}, mu::Vector{Float64}, shape::Vector{Float64}, rho::Vector{Float64}, burn_in::Int}
    # τ-finder result, populated only when run_bagol resolved se_adjust=:auto with
    # keep_se_finder=true: the full estimate_se_adjust(...; return_diagnostics=true)
    # NamedTuple. `nothing` otherwise. Render with plot_se_adjust(diagnostics.se_finder).
    se_finder::Union{Nothing, NamedTuple}
    # Linear-motion output (motion=:linear), else nothing. NamedTuple with `velocities`
    # (N×D μm, recovered per-emitter v̂), `axis_mean`, `axis_std` (length-D μm). The
    # plot_report velocity histogram and the summary mean±std read this.
    motion::Union{Nothing, NamedTuple}
    # The field's emitter count at each recorded iteration, clusters weighted by core fraction
    # (unrounded; its histogram is posterior_k). `count_rhat` compares it between runs.
    count_trace::Vector{Float64}
end

# ============================================================================
# Collapsed Gibbs sampler types
# ============================================================================

"""
    _ClusterCache

Workspace of the allocation sweep and of birth/death: one entry per active cluster in slot
order, entry `i` for the cluster in slot `slots[i]`. A move fills what it uses when it starts
and keeps it current while it runs. Nothing is carried from one move to the next, so code
that changes a state's clusters directly cannot leave a stale entry behind.
"""
struct _ClusterCache
    slots::Vector{Int}              # cluster slot of entry i
    entry::Vector{Int}              # entry of a cluster slot (the inverse of `slots`)
    log_ml::Vector{Float64}         # the cluster's `spatial_ml` (sweep only)
    # Bounds that rule out far clusters, from `_position_bound`
    x::Vector{Float64}              # posterior mean (μm)
    y::Vector{Float64}
    spread::Vector{Float64}         # at least the largest x-y variance of that position (μm²)
    headroom::Vector{Float64}       # at least the gain in log prior density a localization can bring
    # The clusters not ruled out for one localization, and their weights
    near::Vector{Int}               # entries, ascending
    log_ml_with::Vector{Float64}    # `spatial_ml` with the localization added (sweep only)
    log_weight::Vector{Float64}     # log predictive of the localization
    weight::Vector{Float64}         # the same divided by the largest, not logged
end
_ClusterCache() = _ClusterCache(Int[], Int[], (Float64[] for _ in 1:5)..., Int[],
                                (Float64[] for _ in 1:3)...)

"""
    CollapsedState

MCMC state for the collapsed Gibbs sampler. Stores only assignments
(which locs belong to which cluster) — emitter positions are derived
from ClusterStats sufficient statistics.

Cluster slots are pre-allocated and reused via the `active` bitvector.
The workspace buffers `_perm` and `_cache` are reused by the moves: a sweep allocates only when
`_cache` has to grow, for the first time or for more clusters than before.
"""
mutable struct CollapsedState{S<:AbstractSpatialModel, A<:AbstractAllocationModel, CS<:AbstractClusterStats, LP<:AbstractLocPrecision}
    assignments::Vector{Int16}      # assignments[i] = cluster label for loc i
    clusters::Vector{CS}            # Pre-allocated slots (concrete ClusterStats{D,L})
    active::BitVector               # Which slots are in use
    n_active::Int                   # Number of active clusters
    spatial::S                      # Spatial prior model (FlatSpatial or LocmixSpatial)
    allocation::A                   # Allocation model
    use_poisson_k_prior::Bool       # Whether the target includes Poisson(ρA) K prior

    # Precomputed loc precisions (computed once, locs don't change)
    _loc_precs::Vector{LP}          # concrete LocPrecision{D,L}

    # Workspace buffers (reused across iterations)
    _perm::Vector{Int}              # Permutation for Gibbs sweep
    _cache::_ClusterCache
end

# With an empty workspace and the active slots counted.
CollapsedState(assignments, clusters, active, spatial, allocation, use_poisson_k_prior, loc_precs) =
    CollapsedState(assignments, clusters, active, count(active), spatial, allocation,
                   use_poisson_k_prior, loc_precs, collect(1:length(assignments)),
                   _ClusterCache())

"""
    BaGoLResult

Complete result from collapsed BaGoL analysis.
"""
struct BaGoLResult
    emitters::Vector{<:SMLMData.Emitter2DFit}  # Point estimates
    diagnostics::BaGoLDiagnostics
    accumulators::Dict{Symbol, Any}           # Named accumulator results
    archive_path::Union{Nothing, String}
end

"""
    CollapsedChainResult

Result from a single collapsed chain (one partition).
Lightweight — no sample storage, just final state + accumulator results.
"""
struct CollapsedChainResult
    state::CollapsedState
    μ::Float64
    shape::Float64
    ρ::Float64                 # emitter density (emitters per μm²)
    accumulators::Vector{Any}  # accumulator result objects
    acceptance::Dict{Symbol, Tuple{Int, Int}}  # (accepted, total) per move type
    n_iterations::Int
end
