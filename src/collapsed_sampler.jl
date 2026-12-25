# Collapsed Gibbs sampler for BaGoL
#
# Main sampler loop that coordinates allocation Gibbs sweeps,
# block birth/death moves, hierarchical updates, and accumulators.

# ============================================================================
# State initialization and main sampler
# ============================================================================

"""
    initialize_collapsed_state(locs, spatial_model, allocation_model) -> CollapsedState

Initialize collapsed state: all locs in one cluster.
"""
function initialize_collapsed_state(locs::Vector{<:SMLMData.AbstractEmitter},
                                     sp::AbstractSpatialModel,
                                     am::AbstractAllocationModel=DMAllocation();
                                     use_poisson_k_prior::Bool=_uses_poisson_k_prior(sp))
    N = length(locs)

    # Build precisions first (spatial-model-aware: MotionSpatial → MotionLocPrecision
    # carrying time), then the initial cluster from them so the cluster-stats type
    # matches the model (static → ClusterStats, motion → MotionClusterStats).
    _loc_precs = precompute_loc_precisions(locs, sp)

    cs = empty_cluster(_loc_precs)
    for lp in _loc_precs
        cs = add_loc(cs, lp)
    end

    assignments = fill(Int16(1), N)
    clusters = [cs]
    active = BitVector([true])
    n_active = 1

    max_K = max(N, 16)
    _perm = collect(1:N)
    _active_slots = Vector{Int}(undef, max_K)
    _log_probs = Vector{Float64}(undef, max_K + 1)
    _rollback_assignments = similar(assignments)
    _rollback_clusters = similar(clusters)
    _rollback_active = similar(active)

    return CollapsedState(assignments, clusters, active, n_active, sp, am,
                          use_poisson_k_prior,
                          _loc_precs,
                          _perm, _active_slots, _log_probs,
                          _rollback_assignments, _rollback_clusters, _rollback_active)
end

# Backward-compatible: accept UniformSpatialPrior → FlatSpatial
function initialize_collapsed_state(locs::Vector{<:SMLMData.AbstractEmitter},
                                     spatial_prior::UniformSpatialPrior,
                                     am::AbstractAllocationModel=DMAllocation();
                                     kwargs...)
    initialize_collapsed_state(locs, FlatSpatial(log(area(spatial_prior))), am; kwargs...)
end

"""
    initialize_from_assignments(assignments, locs) -> CollapsedState

Initialize a CollapsedState from an explicit assignment vector.
Used for diagnostics (transition matrix test, kernel verification).

`assignments[i]` is the 1-based cluster label for localization `i`.
All workspace buffers and precomputed data (LocPrecision)
are built fresh.
"""
function initialize_from_assignments(assignments::AbstractVector{<:Integer},
                                      locs::Vector{<:SMLMData.AbstractEmitter};
                                      sp::AbstractSpatialModel=FlatSpatial(log(area(UniformSpatialPrior(locs)))),
                                      am::AbstractAllocationModel=DMAllocation(),
                                      use_poisson_k_prior::Bool=_uses_poisson_k_prior(sp))
    N = length(locs)
    @assert length(assignments) == N "Assignment length must match number of locs"

    assign16 = Vector{Int16}(assignments)
    max_cluster = maximum(assign16)
    _loc_precs = precompute_loc_precisions(locs, sp)
    clusters = [empty_cluster(_loc_precs) for _ in 1:max_cluster]
    active = falses(max_cluster)

    for (i, a) in enumerate(assign16)
        if a > 0
            clusters[a] = add_loc(clusters[a], _loc_precs[i])
            active[a] = true
        end
    end
    n_active = count(active)

    max_K = max(N, 16)
    _perm = collect(1:N)
    _active_slots = Vector{Int}(undef, max_K)
    _log_probs = Vector{Float64}(undef, max_K + 1)
    _rollback_assignments = similar(assign16)
    _rollback_clusters = similar(clusters)
    _rollback_active = similar(active)

    return CollapsedState(assign16, clusters, active, n_active, sp, am,
                          use_poisson_k_prior,
                          _loc_precs,
                          _perm, _active_slots, _log_probs,
                          _rollback_assignments, _rollback_clusters, _rollback_active)
end

"""
    run_collapsed_chain(locs; kwargs...) -> CollapsedChainResult

Run the collapsed Gibbs sampler on a set of localizations.

# Arguments
- `locs`: Vector of localizations (Emitter2DFit or similar)
- `n_iterations=10000`: Total MCMC iterations. This single-partition primitive
  deliberately defaults to a longer chain than `run_bagol` (4000 iterations).
- `burn_in=2000`: Burn-in iterations before accumulating
- `initial_assignments=nothing`: Optional initial assignment vector.
  If provided, the chain starts from this state instead of all-in-one.
  Used for diagnostics (transition matrix test, kernel verification).
- `shape=2.0`: Initial Gamma shape for count distribution. A learned shape stays within 0.5 to
  50, and a start outside is moved to the nearer end.
- `learn_distribution=true`: Control count distribution learning.
  `true`=learn both μ and shape, `false`=fix both,
  `:mu`=learn μ only (fix shape), `:shape`=learn shape only (fix μ)
- `learn_rho=true`: Learn Poisson-K emitter density ρ independently of μ/shape.
  (Single chain: ρ ~ Gamma(a + K, 1/(b + A)) with A the chain's own spatial area;
  `run_bagol`'s partitioned update uses the analyzed field area instead.)
  The prior is Gamma(`ρ_prior_shape`, `ρ_prior_rate`), the rate an area in μm²; `nothing`
  sets it to 300 times the median σ_x·σ_y of the localizations.
  For fully fixed hyperparameters, set both `learn_distribution=false` and
  `learn_rho=false`.
- `rho=nothing`: Initial ρ in emitters per unit area. If provided with
  `learn_rho=false`, hold this fixed for Fazel-style fixed-ρ-over-bounding-box
  flat Poisson-K runs. When `nothing` and the target has a Poisson K prior (`:ipp`,
  `:flat`), ρ starts at `N/(μ₀·A)` (μ₀ = the initial μ, A = the chain's exposure) so a
  run that never reaches a hierarchical update starts from a data-scaled density.
- `spatial_model=:locmix`: `:ipp` (inhomogeneous Poisson process: a fixed pilot intensity
  map g, bandwidth `intensity_bandwidth`, times the global density ρ; partition-invariant),
  `:flat` (uniform) or `:locmix` (the default; localization mixture, depends on the
  partitioning; 2D only, 3D localizations need `:flat` or `:ipp`).
  The chain's exposure is the padded, floored `UniformSpatialPrior` area (as `:flat`), the
  map is built from `locs` and normalized over that box, so at g ≡ 1 `:ipp` equals `:flat`.
- `intensity_bandwidth=0.2`: Pilot-intensity kernel bandwidth h (μm) for `:ipp`.
- `intensity_map=nothing`: A prebuilt [`IntensityMap`](@ref) for `:ipp` (built over a
  larger field and shared by several chains); its exposure is
  `exposure(map, length(locs))`.
- `hierarchical_interval=100`: Iterations between μ/shape MH updates (at least 1)
- `accumulators=AbstractAccumulator[]`: List of accumulators to update after burn-in
- `verbose=false`: Print progress
- `callback`: Optional callback `(iter, state, μ, shape) -> nothing`
- `callback_interval=1`: How often to call callback (at least 1 when a callback is given)
# Move distribution
- 50%: Allocation Gibbs sweep (full sweep per iteration)
- 25%: Split/merge (K ± 1, restricted Gibbs scan; one attempt per $(_EMITTERS_PER_SM_ATTEMPT) expected emitters)
- 25%: Birth/death (K ± 1, singleton detach/absorb)
- `n_restricted_scans=5`: Jain-Neal restricted Gibbs scans per split/merge.
  0 = sequential allocation only (Round 3 behavior).
  >0 = launch + (n-1) intermediate sweeps + 1 final sweep with density.
- `n_bd_substeps=5`: Number of birth/death attempts per BD selection.
  Multiple substeps increase K-transition throughput without changing the
  target distribution. Each substep is independent MH with proper acceptance.
"""
function run_collapsed_chain(
    locs::Vector{<:SMLMData.AbstractEmitter};
    n_iterations::Int = 10000,
    burn_in::Int = 2000,
    initial_assignments::Union{Nothing, AbstractVector{<:Integer}} = nothing,
    shape::Float64 = 2.0,
    learn_distribution::Union{Bool, Symbol} = true,
    learn_rho::Bool = true,
    rho::Union{Nothing, Float64} = nothing,
    μ_prior_shape::Float64 = 2.0,
    μ_prior_scale::Float64 = 5.0,
    shape_prior_shape::Float64 = 2.0,
    shape_prior_scale::Float64 = 1.0,
    ρ_prior_shape::Float64 = 2.0,
    ρ_prior_rate::Union{Nothing, Float64} = nothing,
    hierarchical_interval::Int = 100,
    accumulators::Vector{<:AbstractAccumulator} = AbstractAccumulator[],
    verbose::Bool = false,
    callback::Union{Function, Nothing} = nothing,
    callback_interval::Int = 1,
    n_restricted_scans::Int = 5,
    n_bd_substeps::Int = 5,
    gamma::Union{Nothing, Float64} = nothing,
    allocation_model::Symbol = :dm,
    spatial_model::Symbol = :locmix,
    intensity_bandwidth::Float64 = DEFAULT_INTENSITY_BANDWIDTH,
    intensity_map::Union{Nothing, IntensityMap} = nothing,
    k_prior::Symbol = :auto,
    motion::Symbol = :none,
    motion_sigma::Float64 = 0.002,
)
    N = length(locs)
    if N == 0
        error("No localizations provided")
    end
    _require_valid_fits(locs, "run_collapsed_chain")
    ρ_rate = _rho_prior_rate(ρ_prior_rate, locs)

    allocation_model in (:dm, :decoupled, :categorical) ||
        throw(ArgumentError("allocation_model must be :dm, :decoupled, or :categorical (got :$allocation_model)"))
    am = if allocation_model === :dm
        DMAllocation(gamma)
    elseif allocation_model === :decoupled
        DecoupledAllocation()
    else  # :categorical
        CategoricalAllocation()
    end

    k_prior in (:auto, :poisson, :none) ||
        throw(ArgumentError("k_prior must be :auto, :poisson, or :none (got :$k_prior)"))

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
    # Both intervals divide the iteration count; refuse zero before any sampling.
    hierarchical_interval >= 1 || throw(ArgumentError(
        "hierarchical_interval must be at least 1 (got $hierarchical_interval)"))
    callback === nothing || callback_interval >= 1 || throw(ArgumentError(
        "callback_interval must be at least 1 with a callback (got $callback_interval)"))

    # Construct spatial model
    spatial_model in (:ipp, :locmix, :flat) ||
        throw(ArgumentError("spatial_model must be :ipp, :locmix or :flat " *
                            "(got :$spatial_model)"))
    intensity_map === nothing || spatial_model === :ipp ||
        throw(ArgumentError("intensity_map is only used with spatial_model=:ipp " *
                            "(got :$spatial_model)"))
    motion in (:none, :linear) ||
        throw(ArgumentError("motion must be :none or :linear (got :$motion)"))
    # The mixture prior's grid is a map of x and y; a third axis would go uncharged.
    if spatial_model === :locmix && motion === :none && any(l -> hasproperty(l, :z), locs)
        throw(ArgumentError("spatial_model=:locmix (the default) has a prior over x and y " *
            "only, so 3D localizations are over-split. Pass spatial_model=:flat or :ipp."))
    end
    motion === :linear && verbose &&
        println("motion=:linear uses the motion model's own spatial prior " *
        "(flat position + velocity); spatial_model=:$spatial_model is not applied")
    sp = if motion === :linear
        # Linear per-emitter motion: flat μ + Gaussian velocity prior (σ = motion_sigma μm
        # per-axis end-to-end drift). Global time reference from the loc frame range.
        _frames = Float64[Float64(l.frame) for l in locs]
        _fmin, _fmax = extrema(_frames)
        _t0 = (_fmin + _fmax) / 2
        _span = max(_fmax - _fmin, 1.0)
        motion_spatial(locs, motion_sigma, log(area(UniformSpatialPrior(locs))), _t0, _span)
    elseif spatial_model === :locmix
        LocmixSpatial(locs)
    elseif spatial_model === :ipp
        if intensity_map === nothing
            # Same exposure as standalone flat (padded, floored, positive for singleton /
            # collinear / co-located data); the map is normalized over that same box.
            box = UniformSpatialPrior(locs)
            IntensitySpatial(build_intensity_map(locs, box;
                bandwidth=intensity_bandwidth), N)
        else
            IntensitySpatial(intensity_map, N)
        end
    else
        FlatSpatial(log(area(UniformSpatialPrior(locs))))
    end

    # Resolve k_prior into a concrete bool. The Poisson(ρA) prior in the
    # current sampler is the flat-area-cancelled form e^{-ρA}ρ^K/K! — it
    # only matches a true Poisson(ρA) K prior when paired with flat ML's
    # A^-K cancellation. Allow :poisson for flat or IPP spatial models to avoid
    # silently mixing inconsistent target pieces.
    use_poisson_k_prior = if k_prior === :poisson
        spatial_model in (:flat, :ipp) ||
            throw(ArgumentError("k_prior=:poisson is only valid with " *
                "spatial_model=:flat or :ipp " *
                "(the prior is the flat-area-cancelled form). " *
                "Got spatial_model=:$spatial_model"))
        true
    elseif k_prior === :none
        false
    else  # :auto — derive from spatial model
        _uses_poisson_k_prior(sp)
    end

    # Initialize from explicit assignments or default (all-in-one)
    if initial_assignments !== nothing
        state = initialize_from_assignments(initial_assignments, locs;
            sp=sp, am=am, use_poisson_k_prior=use_poisson_k_prior)
    else
        state = initialize_collapsed_state(locs, sp, am;
            use_poisson_k_prior=use_poisson_k_prior)
    end

    μ = μ_prior_shape * μ_prior_scale  # Initial μ from prior mean
    current_shape = shape
    A = spatial_area(state.spatial)
    use_data_start = use_poisson_k_prior && _data_scaled_rho_start(state.spatial)
    ρ = _initial_rho(rho, use_data_start, N, μ, A, ρ_prior_shape, ρ_rate)

    acceptance = Dict{Symbol, Tuple{Int, Int}}(
        :gibbs_sweep => (0, 0),
        :split => (0, 0),
        :merge => (0, 0),
        :birth => (0, 0),
        :death => (0, 0),
    )

    config_nt = (
        μ_prior_shape = μ_prior_shape,
        μ_prior_scale = μ_prior_scale,
        shape_prior_shape = shape_prior_shape,
        shape_prior_scale = shape_prior_scale,
        ρ_prior_shape = ρ_prior_shape,
        ρ_prior_rate = ρ_rate,
        allocation_model = allocation_model,
        gamma = gamma,
    )

    for iter in 1:n_iterations
        r = rand()

        if r < 0.50
            # Gibbs allocation sweep (always "accepts" — it's exact Gibbs)
            gibbs_allocation_sweep!(state, locs, μ, current_shape)
            prev = acceptance[:gibbs_sweep]
            acceptance[:gibbs_sweep] = (prev[1] + 1, prev[2] + 1)
        elseif r < 0.75
            # Split-merge
            for _sm in 1:_n_split_merge(N, μ)
                accepted, move_type = propose_split_merge!(state, locs, μ, current_shape, ρ;
                                                            n_restricted_scans=n_restricted_scans)
                prev = acceptance[move_type]
                acceptance[move_type] = (prev[1] + (accepted ? 1 : 0), prev[2] + 1)
            end
        else
            # Birth-death (multiple substeps for K-mixing throughput)
            for _bd in 1:n_bd_substeps
                accepted, move_type = propose_birth_death!(state, locs, μ, current_shape, ρ)
                prev = acceptance[move_type]
                acceptance[move_type] = (prev[1] + (accepted ? 1 : 0), prev[2] + 1)
            end
        end

        # Hierarchical updates
        if iter % hierarchical_interval == 0
            if _learn_mu
                μ = _update_mu_collapsed(state, μ, current_shape, config_nt)
            end
            if _learn_shape
                current_shape = _update_shape_collapsed(state, μ, current_shape, config_nt)
            end
            # Conjugate ρ update only when rho learning is enabled and the
            # target actually uses the Poisson(ρA) K prior.
            if learn_rho && _uses_poisson_k_prior(state)
                ρ = _update_rho_collapsed(state, A, config_nt)
            end
        end

        # Update accumulators after burn-in
        if iter > burn_in
            for acc in accumulators
                accumulator_update!(acc, state, locs, μ, current_shape, iter)
            end
        end

        # Callback
        if callback !== nothing && iter % callback_interval == 0
            callback(iter, state, μ, current_shape)
        end

        # Progress
        if verbose && iter % 1000 == 0
            K = state.n_active
            shape_str = _learn_shape ? ", shape=$(round(current_shape, digits=2))" : ""
            println("Iter $iter: K=$K, μ=$(round(μ, digits=2))$shape_str, ρ=$(round(ρ, digits=4))")
        end
    end

    if verbose
        println("\nAcceptance rates:")
        for (move, (acc, tot)) in acceptance
            rate = tot > 0 ? round(100 * acc / tot, digits=1) : 0.0
            println("  $move: $rate% ($acc/$tot)")
        end
    end

    # Collect accumulator results
    acc_results = [accumulator_result(acc) for acc in accumulators]

    return CollapsedChainResult(state, μ, current_shape, ρ, acc_results, acceptance, n_iterations)
end

"""
    run_collapsed_iterations!(state, locs, n, μ, shape, accumulators, burn_in, current_iter;
                              acceptance=nothing)

Run n iterations on an existing collapsed state. Used for synchronized partitioned execution.
Returns updated_current_iter. If `acceptance` dict is provided, accumulates (accepted, total) counts.
"""
function run_collapsed_iterations!(
    state::CollapsedState,
    locs::Vector{<:SMLMData.AbstractEmitter},
    n::Int,
    μ::Float64,
    shape::Float64,
    ρ::Float64,
    accumulators::Vector{<:AbstractAccumulator},
    burn_in::Int,
    current_iter::Int;
    acceptance::Union{Dict{Symbol, Tuple{Int, Int}}, Nothing}=nothing,
    n_restricted_scans::Int = 5,
    n_bd_substeps::Int = 5
)
    for _ in 1:n
        current_iter += 1

        r = rand()
        if r < 0.50
            gibbs_allocation_sweep!(state, locs, μ, shape)
            if acceptance !== nothing
                prev = acceptance[:gibbs_sweep]
                acceptance[:gibbs_sweep] = (prev[1] + 1, prev[2] + 1)
            end
        elseif r < 0.75
            for _sm in 1:_n_split_merge(length(locs), μ)
                accepted, move_type = propose_split_merge!(state, locs, μ, shape, ρ;
                                                            n_restricted_scans=n_restricted_scans)
                if acceptance !== nothing
                    prev = acceptance[move_type]
                    acceptance[move_type] = (prev[1] + (accepted ? 1 : 0), prev[2] + 1)
                end
            end
        else
            for _bd in 1:n_bd_substeps
                accepted, move_type = propose_birth_death!(state, locs, μ, shape, ρ)
                if acceptance !== nothing
                    prev = acceptance[move_type]
                    acceptance[move_type] = (prev[1] + (accepted ? 1 : 0), prev[2] + 1)
                end
            end
        end

        # Update accumulators after burn-in
        if current_iter > burn_in
            for acc in accumulators
                accumulator_update!(acc, state, locs, μ, shape, current_iter)
            end
        end
    end

    return current_iter
end

"""Output emitter type for a given cluster-stats feature dimension."""
output_emitter_type(::Type{<:ClusterStats{2}}) = SMLMData.Emitter2DFit{Float64}
output_emitter_type(::Type{<:ClusterStats{3}}) = SMLMData.Emitter3DFit{Float64}

"""
    make_emitter(cs, id) -> Emitter2DFit / Emitter3DFit

Build the output emitter for a cluster from its posterior mean + covariance.
Dispatches on the feature dimension: 2D → Emitter2DFit, 3D → Emitter3DFit.
The field `photons` holds the number of localizations in the cluster, not photons.
"""
function make_emitter(cs::ClusterStats{2}, id::Int)
    mx, my = posterior_mean(cs)
    Σ_xx, Σ_xy, Σ_yy = posterior_cov(cs)
    return SMLMData.Emitter2DFit{Float64}(
        mx, my, Float64(cs.n), 0.0,
        sqrt(max(Σ_xx, 0.0)), sqrt(max(Σ_yy, 0.0)), Σ_xy,
        0.0, 0.0, 1, 1, 0, id)
end

function make_emitter(cs::ClusterStats{3}, id::Int)
    mx, my, mz = posterior_mean(cs)
    Σ_xx, Σ_yy, Σ_zz, Σ_xy, Σ_xz, Σ_yz = posterior_cov(cs)
    return SMLMData.Emitter3DFit{Float64}(
        mx, my, mz, Float64(cs.n), 0.0,
        sqrt(max(Σ_xx, 0.0)), sqrt(max(Σ_yy, 0.0)), sqrt(max(Σ_zz, 0.0)),
        Σ_xy, Σ_xz, Σ_yz,
        0.0, 0.0, 1, 1, 0, id)
end

# The spatial model matters only where it holds more than the prior of a position (motion.jl).
make_emitter(cs, ::AbstractSpatialModel, id::Int) = make_emitter(cs, id)

function extract_emitters(state::CollapsedState,
                           locs::Vector{<:SMLMData.AbstractEmitter})
    ET = output_emitter_type(eltype(state.clusters))
    emitters = ET[]
    id = 0
    for (j, cs) in enumerate(state.clusters)
        state.active[j] || continue
        cs.n == 0 && continue
        id += 1
        push!(emitters, make_emitter(cs, state.spatial, id))
    end
    return emitters
end
