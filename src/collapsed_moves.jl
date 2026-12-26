# Collapsed Gibbs sampler moves for BaGoL
#
# Move types:
# 1. Allocation Gibbs sweep — reassign each loc among K clusters (K fixed)
# 2. Split — divide one cluster into two via restricted Gibbs scan
# 3. Merge — combine two clusters into one
# 4. Birth — detach a loc from its cluster as a new singleton (K+1)
# 5. Death — absorb a singleton into another cluster (K-1)

# ============================================================================
# Allocation model dispatch
# ============================================================================

"""
    DMAllocation(gamma=nothing)

DM/Polya partition prior: P(z|K,N) ∝ ∏_k Γ(n_k + γ).

- `gamma=nothing`: use count-distribution shape as γ (default, preserves NegBin identity)
- `gamma=<Float64>`: fixed DM concentration, independent of count shape
"""
struct DMAllocation <: AbstractAllocationModel
    gamma::Union{Nothing, Float64}
end
DMAllocation() = DMAllocation(nothing)

"""Decoupled allocation: no partition prior. Spatial ML determines z."""
struct DecoupledAllocation <: AbstractAllocationModel end

"""
    CategoricalAllocation

Labeled categorical allocation with equal-weight categories: each loc
independently picks a label uniformly from {1..K}. Yields P(z|K) = K^(-N)
regardless of resulting cluster sizes — matches Fazel et al. supplement
(after analytically integrating θ_k under uniform prior, the labeled
allocation factor is exactly K^(-N)).

At fixed K, behavior matches DecoupledAllocation: predictive-only Gibbs,
no DM correction. At K-changing MH (split/merge, birth/death), this
allocation contributes Δ_alloc = -N·log(K_new/K_old), which previous
:decoupled was missing (it contributed 0 across K).
"""
struct CategoricalAllocation <: AbstractAllocationModel end

"""Effective DM concentration: explicit gamma if set, otherwise fall back to shape."""
@inline dm_gamma(am::DMAllocation, shape::Float64) = am.gamma === nothing ? shape : am.gamma
@inline dm_gamma(::DecoupledAllocation, shape::Float64) = shape
@inline dm_gamma(::CategoricalAllocation, shape::Float64) = shape  # unused

"""Partition prior log-ratio for MH acceptance."""
@inline partition_prior(am::DMAllocation, state, N, shape) = _log_dm_partition(state, N, dm_gamma(am, Float64(shape)))
@inline partition_prior(::DecoupledAllocation, state, N, shape) = 0.0
@inline partition_prior(::CategoricalAllocation, state, N, shape) = -Float64(N) * log(Float64(state.n_active))

# Change of the log partition prior when one of K clusters splits into parts of n_a and n_b.
_partition_prior_split(::DMAllocation, K::Int, N::Int, γ::Float64, n_a::Int, n_b::Int) =
    loggamma((K + 1) * γ) - loggamma(K * γ) - loggamma(γ) -
    loggamma(N + (K + 1) * γ) + loggamma(N + K * γ) +
    loggamma(n_a + γ) + loggamma(n_b + γ) - loggamma(n_a + n_b + γ)
_partition_prior_split(::DecoupledAllocation, K::Int, N::Int, γ::Float64, n_a::Int, n_b::Int) = 0.0
_partition_prior_split(::CategoricalAllocation, K::Int, N::Int, γ::Float64, n_a::Int, n_b::Int) =
    -N * log((K + 1) / K)

"""MH correction factor for Gibbs allocation (DM ratio or 1.0)."""
@inline mh_correction(::DMAllocation, n_new, n_old, γ) = min(1.0, (n_new + γ) / (n_old + γ))
@inline mh_correction(::DecoupledAllocation, n_new, n_old, γ) = 1.0
@inline mh_correction(::CategoricalAllocation, n_new, n_old, γ) = 1.0

"""Restricted Gibbs step: sample + density for DM (MH-corrected) allocation."""
function _restricted_step(::DMAllocation, was_in_b, q_b, n_a, n_b, γ, track_density)
    if was_in_b
        α_to_a = min(1.0, (n_a + γ) / (n_b + γ))
        proposed_a = rand() >= q_b
        ends_in_b = !(proposed_a && rand() < α_to_a)
    else
        α_to_b = min(1.0, (n_b + γ) / (n_a + γ))
        proposed_b = rand() < q_b
        ends_in_b = proposed_b && rand() < α_to_b
    end
    log_q_step = 0.0
    if track_density
        if was_in_b
            α_to_a = min(1.0, (n_a + γ) / (n_b + γ))
            log_q_step = ends_in_b ?
                log(max(q_b + (1.0 - q_b) * (1.0 - α_to_a), 1e-300)) :
                log(max((1.0 - q_b) * α_to_a, 1e-300))
        else
            α_to_b = min(1.0, (n_b + γ) / (n_a + γ))
            log_q_step = ends_in_b ?
                log(max(q_b * α_to_b, 1e-300)) :
                log(max((1.0 - q_b) + q_b * (1.0 - α_to_b), 1e-300))
        end
    end
    return ends_in_b, log_q_step
end

"""Restricted Gibbs step: exact predictive for decoupled allocation."""
function _restricted_step(::DecoupledAllocation, was_in_b, q_b, n_a, n_b, γ, track_density)
    ends_in_b = rand() < q_b
    log_q_step = track_density ? (ends_in_b ? log(q_b) : log(1.0 - q_b)) : 0.0
    return ends_in_b, log_q_step
end

"""Restricted Gibbs step: categorical allocation behaves like decoupled at fixed K."""
_restricted_step(::CategoricalAllocation, was_in_b, q_b, n_a, n_b, γ, track_density) =
    _restricted_step(DecoupledAllocation(), was_in_b, q_b, n_a, n_b, γ, track_density)

"""Transition density step for DM (MH-corrected)."""
function _transition_density_step(::DMAllocation, was_in_b, target_in_b, q_b, n_a, n_b, γ)
    if was_in_b
        α = min(1.0, (n_a + γ) / (n_b + γ))
        return target_in_b ?
            log(max(q_b + (1.0 - q_b) * (1.0 - α), 1e-300)) :
            log(max((1.0 - q_b) * α, 1e-300))
    else
        α = min(1.0, (n_b + γ) / (n_a + γ))
        return target_in_b ?
            log(max(q_b * α, 1e-300)) :
            log(max((1.0 - q_b) + q_b * (1.0 - α), 1e-300))
    end
end

"""Transition density step for decoupled (simple Gibbs)."""
function _transition_density_step(::DecoupledAllocation, was_in_b, target_in_b, q_b, n_a, n_b, γ)
    return target_in_b ? log(max(q_b, 1e-300)) : log(max(1.0 - q_b, 1e-300))
end

"""Transition density step for categorical: same as decoupled at fixed K."""
_transition_density_step(::CategoricalAllocation, was_in_b, target_in_b, q_b, n_a, n_b, γ) =
    _transition_density_step(DecoupledAllocation(), was_in_b, target_in_b, q_b, n_a, n_b, γ)

# ============================================================================
# Helpers
# ============================================================================

"""
    _find_inactive_slot(state) -> Int

Find an inactive cluster slot, growing the arrays if needed.
Zero-allocation when an inactive slot exists.
"""
function _find_inactive_slot(state::CollapsedState)
    @inbounds for i in eachindex(state.active)
        if !state.active[i]
            return i
        end
    end
    # Grow arrays
    push!(state.clusters, zero(eltype(state.clusters)))
    push!(state.active, false)
    return length(state.clusters)
end

"""
    _activate_cluster!(state, slot, cs)

Activate a cluster slot with given stats.
"""
function _activate_cluster!(state::CollapsedState, slot::Integer, cs::AbstractClusterStats)
    state.clusters[slot] = cs
    state.active[slot] = true
    state.n_active += 1
end

"""
    _deactivate_cluster!(state, slot)

Deactivate a cluster slot.
"""
function _deactivate_cluster!(state::CollapsedState, slot::Integer)
    state.clusters[slot] = zero(eltype(state.clusters))
    state.active[slot] = false
    state.n_active -= 1
end

"""
    _log_count_posterior(K, N, shape, μ) -> Float64

Count-model posterior for K emitters (Fazel et al. 2022).

  P(K|N) ∝ P(N|K, μ, α) = NegBin(N; K×α, α/(α+μ))

No separate prior on K — the NegBin likelihood regularizes K through its
shape parameter Kα. Under the localization mixture prior there is no spatial
Poisson process, so no Poisson(λA) prior on K exists.

Callers pass the current μ (fixed, or learned at each sync when
`learn_distribution` includes μ).
"""
function _log_count_posterior(K::Int, N::Int,
                              shape::Float64, μ::Float64)
    p = shape / (shape + μ)
    return logpdf(NegativeBinomial(K * shape, p), N)
end

# ============================================================================
# Clusters too far from a localization to take it
# ============================================================================
#
# The sweep and birth/death weigh every active cluster k by the predictive density of one
# localization l and draw one. Almost all of that weight is on the few clusters near l. The
# others are left out, but only after a bound shows that their weight does not count.
#
# With a flat position prior and the emitter position integrated out, the predictive is a
# normal density in the distance vector δ between l and the cluster's posterior mean θ̂_k:
#
#     w_k = N(δ; 0, S),   S = Σ_l + Λ_k⁻¹   (localization covariance + posterior covariance).
#
# S ⪰ Σ_l gives |S| ≥ |Σ_l|. The part of δ in the x-y plane, of length d, gives
# δᵀS⁻¹δ ≥ d²/λ, with λ the largest variance of the x-y block of S, and
# λ ≤ s_l + s_k when s_l and s_k are at least the largest variance of the two x-y blocks.
# The largest sum of absolute values along a row is such an s for any covariance matrix
# (Gershgorin), whatever its axes and correlation. Hence in D dimensions
#
#     log w_k ≤ c_l - d²/(2(s_l + s_k)),   c_l = -(D/2)log(2π) - ½log|Σ_l|.
#
# :ipp and :locmix multiply w_k by g(θ̂_k with l)/g(θ̂_k), with g the prior density at the
# posterior mean. That factor is at most exp(h_k), h_k = max log g - log g(θ̂_k); h_k = 0 for
# :flat. With w_ref the weight of any one cluster, computed in full, cluster k is left out
# exactly when
#
#     c_l + h_k - d²/(2(s_l + s_k)) < log w_ref - 50,   which gives w_k < e⁻⁵⁰ w_ref.
#
# Cluster labels are Int16, so at most 32767 clusters are left out together. Their share of
# the summed weight is below 32767·e⁻⁵⁰ = 6e-18, less than the rounding of that sum (2⁻⁵³ =
# 1.1e-16): the draw is the one over all clusters, and the target is unchanged. If the
# reference explains l badly the bound moves out with it, up to weighing every cluster, so no
# separate rule is needed for a localization that no cluster explains well.
#
# Clusters without such a bound (linear motion, several cues) are always weighed.
const _NEGLIGIBLE = 50.0

"""At least the largest eigenvalue of the x-y block of a covariance matrix."""
@inline _xy_variance_bound(Σ::SMatrix) = max(Σ[1, 1], Σ[2, 2]) + abs(Σ[1, 2])

"""
At least the gain in log prior density at a posterior mean that starts from `(x, y)`. Infinite,
so that no cluster is left out, for a spatial model that does not say.
"""
@inline _prior_headroom(::AbstractSpatialModel, x::Float64, y::Float64) = Inf
@inline _prior_headroom(::FlatSpatial, x::Float64, y::Float64) = 0.0
@inline _prior_headroom(sp::IntensitySpatial, x::Float64, y::Float64) =
    sp.map.log_max - log_intensity(sp.map, x, y)
@inline _prior_headroom(sp::LocmixSpatial, x::Float64, y::Float64) =
    sp.grid.log_max - log_prior_locmix(sp.grid, x, y)

"""
    _position_bound(cs, sp) -> (x, y, s_k, h_k)
    _position_bound(lp) -> (x, y, s_l, c_l)

A cluster's or a localization's part of the bound above. A cluster without one gets infinite
`s_k` and `h_k`, which never rule it out.
"""
@inline function _position_bound(cs::ClusterStats, sp::AbstractSpatialModel)
    det(cs.Λ) > 0 || return (0.0, 0.0, Inf, Inf)
    Σ = inv(cs.Λ)
    θ = Σ * cs.η
    return θ[1], θ[2], _xy_variance_bound(Σ), _prior_headroom(sp, θ[1], θ[2])
end
@inline _position_bound(::AbstractClusterStats, ::AbstractSpatialModel) = (0.0, 0.0, Inf, Inf)
@inline _position_bound(lp::LocPrecision{D}) where {D} =
    (lp.pos[1], lp.pos[2], _xy_variance_bound(inv(lp.Λ)), -(D / 2) * log(2π) - 0.5 * lp.log_det)
@inline _position_bound(::AbstractLocPrecision) = (0.0, 0.0, 0.0, 0.0)

@inline function _set_bound!(cache::_ClusterCache, i::Int, cs::AbstractClusterStats,
                             sp::AbstractSpatialModel)
    @inbounds cache.x[i], cache.y[i], cache.spread[i], cache.headroom[i] = _position_bound(cs, sp)
    return nothing
end

"""
    _list_clusters!(cache, state, skip=0) -> n

List the active clusters except the one in slot `skip`, with their bounds. Returns how many.
"""
function _list_clusters!(cache::_ClusterCache, state::CollapsedState, skip::Int=0)
    K = state.n_active
    for v in (cache.slots, cache.near)
        resize!(v, K)
    end
    for v in (cache.log_ml, cache.x, cache.y, cache.spread, cache.headroom,
              cache.log_ml_with, cache.log_weight, cache.weight)
        resize!(v, K)
    end
    resize!(cache.entry, length(state.active))
    n = 0
    @inbounds for slot in eachindex(state.active)
        (state.active[slot] && slot != skip) || continue
        n += 1
        cache.slots[n] = slot
        cache.entry[slot] = n
        _set_bound!(cache, n, state.clusters[slot], state.spatial)
    end
    return n
end

"""
    _near_clusters!(cache, n, lp, ref, log_w_ref) -> n_near

List in `cache.near` those of the first `n` entries that the bound does not rule out for the
localization `lp`, given that entry `ref` has log weight `log_w_ref` (`ref = 0` and `-Inf`
when there is none: nothing is ruled out). Entry `ref` is always listed.
"""
@inline function _near_clusters!(cache::_ClusterCache, n::Int, lp::AbstractLocPrecision,
                                 ref::Int, log_w_ref::Float64)
    x, y, s_l, c_l = _position_bound(lp)
    margin = isfinite(log_w_ref) ? c_l - log_w_ref + _NEGLIGIBLE : Inf
    n_near = 0
    @inbounds for i in 1:n
        d² = (x - cache.x[i])^2 + (y - cache.y[i])^2
        far = d² > 2 * (s_l + cache.spread[i]) * (margin + cache.headroom[i])
        cache.near[n_near + 1] = i
        n_near += !far | (i == ref)
    end
    return n_near
end

"""
    _nearest_cluster(cache, n, lp) -> entry

The entry with the largest upper bound on its weight: the reference when no cluster is one
already.
"""
function _nearest_cluster(cache::_ClusterCache, n::Int, lp::AbstractLocPrecision)
    x, y, s_l, _ = _position_bound(lp)
    best = 1
    best_bound = -Inf
    @inbounds for i in 1:n
        d² = (x - cache.x[i])^2 + (y - cache.y[i])^2
        bound = cache.headroom[i] - d² / (2 * (s_l + cache.spread[i]))
        if bound > best_bound
            best = i
            best_bound = bound
        end
    end
    return best
end

"""
    _relative_weights!(cache, n_near) -> (largest, total)

Set `cache.weight` to the weights of the listed clusters divided by the largest. Returns the
log of the largest and the sum of the divided weights.
"""
@inline function _relative_weights!(cache::_ClusterCache, n_near::Int)
    log_weight = cache.log_weight
    @inbounds largest = log_weight[1]
    @inbounds for q in 2:n_near
        log_weight[q] > largest && (largest = log_weight[q])
    end
    total = 0.0
    @inbounds for q in 1:n_near
        w = exp(log_weight[q] - largest)
        cache.weight[q] = w
        total += w
    end
    return largest, total
end

"""Draw one of the listed clusters (its place in `cache.near`) with probability `weight/total`."""
@inline function _draw_near(cache::_ClusterCache, n_near::Int, total::Float64)
    inv_total = 1.0 / total
    u = rand()
    cumsum_p = 0.0
    @inbounds for q in 1:n_near
        cumsum_p += cache.weight[q] * inv_total
        u < cumsum_p && return q
    end
    return n_near       # the probabilities summed to just under 1 and u fell in the gap
end

# ============================================================================
# Allocation Gibbs sweep
# ============================================================================

"""
    gibbs_allocation_sweep!(state, locs, μ, shape)

Full Gibbs sweep: for each loc (random order), reassign among the K active
clusters. Behavior depends on `state.allocation`:
- `DMAllocation`: propose from predictive, MH-correct with DM ratio.
- `DecoupledAllocation`: exact predictive Gibbs, no correction.

Sole occupants are skipped to maintain K during the sweep. Only split/merge
moves change K.

A cluster's marginal likelihood changes only when it loses or gains a localization, so it is
kept (`_ClusterCache`) and not computed again for every localization. Clusters whose weight is
proven negligible are not weighed (`_NEGLIGIBLE`).
"""
function gibbs_allocation_sweep!(state::CollapsedState,
                                  locs::Vector{<:SMLMData.AbstractEmitter},
                                  μ::Float64, shape::Float64)
    N = length(locs)
    loc_precs = state._loc_precs
    clusters = state.clusters
    assignments = state.assignments
    sp = state.spatial
    γ = dm_gamma(state.allocation, Float64(shape))

    # In-place Fisher-Yates shuffle of workspace permutation buffer
    perm = state._perm
    @inbounds for i in N:-1:2
        j = rand(1:i)
        perm[i], perm[j] = perm[j], perm[i]
    end

    cache = state._cache
    K = _list_clusters!(cache, state)  # Fixed for this sweep
    @inbounds for i in 1:K
        cache.log_ml[i] = spatial_ml(clusters[cache.slots[i]], sp)
    end

    @inbounds for loc_pos in 1:N
        loc_idx = perm[loc_pos]
        lp = loc_precs[loc_idx]
        old_slot = Int(assignments[loc_idx])
        old = old_slot > 0 && state.active[old_slot] ? cache.entry[old_slot] : 0  # 0: unassigned

        # Remove loc from its cluster; the weight of returning there is the reference that
        # rules out far clusters.
        log_ml_back = 0.0
        log_w_back = -Inf
        if old > 0
            # Skip sole occupants to maintain K during sweep
            clusters[old_slot].n <= 1 && continue
            clusters[old_slot] = remove_loc(clusters[old_slot], lp)
            cache.log_ml[old] = spatial_ml(clusters[old_slot], sp)
            log_ml_back = spatial_ml(add_loc(clusters[old_slot], lp), sp)
            log_w_back = log_ml_back - cache.log_ml[old]
        end

        # Predictive-only proposal weights (MH-corrected for DM target):
        #   q(z_i = k) ∝ predictive(x_i | cluster_k)
        # MH acceptance handles (n_{-i,k} + γ) DM factor: α = (n_new+γ)/(n_old+γ)
        n_near = _near_clusters!(cache, K, lp, old, log_w_back)
        for q in 1:n_near
            i = cache.near[q]
            log_ml_with = i == old ? log_ml_back :
                          spatial_ml(add_loc(clusters[cache.slots[i]], lp), sp)
            cache.log_ml_with[q] = log_ml_with
            cache.log_weight[q] = log_ml_with - cache.log_ml[i]
        end
        _, total = _relative_weights!(cache, n_near)
        q = _draw_near(cache, n_near, total)
        new = cache.near[q]
        log_ml_new = cache.log_ml_with[q]

        # MH correction via dispatch: DMAllocation corrects with (n+γ) ratio,
        # DecoupledAllocation always returns α=1.0 (no correction)
        if old > 0 && new != old
            n_new = Float64(clusters[cache.slots[new]].n)
            n_old = Float64(clusters[old_slot].n)
            if rand() >= mh_correction(state.allocation, n_new, n_old, γ)
                new = old
                log_ml_new = log_ml_back
            else
                _set_bound!(cache, old, clusters[old_slot], sp)
            end
        end
        slot = cache.slots[new]
        clusters[slot] = add_loc(clusters[slot], lp)
        cache.log_ml[new] = log_ml_new
        _set_bound!(cache, new, clusters[slot], sp)
        assignments[loc_idx] = Int16(slot)
    end
end

# ============================================================================
# Direct K sampling with count-model posterior
# ============================================================================

"""
    _uses_poisson_k_prior(sp) -> Bool

True iff the target includes an explicit Poisson(ρA) K prior. If `learn_rho`
is enabled, these are also the states eligible for ρ hierarchical updates.

Default policy by spatial model (used when the user passes k_prior=:auto):
- FlatSpatial: true (legacy Fazel-with-Poisson-K behavior)
- IntensitySpatial: true (inhomogeneous Poisson process, `:ipp`)
- LocmixSpatial: false (locmix target per docs/math_reference.md)

The CollapsedState method consults the resolved field set at init time —
this allows the user to override the spatial-derived default via
k_prior=:none or :poisson on `run_collapsed_chain` / `run_bagol`.
"""
_uses_poisson_k_prior(::FlatSpatial) = true
_uses_poisson_k_prior(::IntensitySpatial) = true
_uses_poisson_k_prior(::LocmixSpatial) = false
# Motion defaults to DM/count only; k_prior=:poisson can opt in.
_uses_poisson_k_prior(::MotionSpatial) = false
_uses_poisson_k_prior(state::CollapsedState) = state.use_poisson_k_prior

_data_scaled_rho_start(::AbstractSpatialModel) = false
_data_scaled_rho_start(::FlatSpatial) = true
_data_scaled_rho_start(::IntensitySpatial) = true

# Rate b (μm²) of the Gamma(a, b) prior on the emitter density ρ when none is given: an area
# without emitters, set by the localization uncertainty (median σ², in x and y) rather than
# in absolute units, so the answer does not depend on the size of the field or on the length
# unit. It is small against any field of many emitters and large against the scatter of one
# emitter, whose own bounding box would otherwise be read as a tiny, very dense field.
const _RHO_PRIOR_RATE_SIGMA2 = 300.0
_rho_prior_rate(rate::Real, locs) = Float64(rate)
_rho_prior_rate(::Nothing, locs) =
    _RHO_PRIOR_RATE_SIGMA2 * median(Float64(l.σ_x) * Float64(l.σ_y) for l in locs)

# Without a Poisson K prior (:locmix) ρ is not in the target and keeps its start value:
# report NaN, not a number that reads as a measured density.
_reported_rho(state::CollapsedState, ρ::Float64) = _uses_poisson_k_prior(state) ? ρ : NaN

function _initial_rho(rho, use_data_start::Bool, N, μ0, A, a, b)
    return rho !== nothing ? Float64(rho) : use_data_start ? N / (μ0 * A) : a / b
end

"""
    _total_spatial_lml(state) -> Float64

Sum of log marginal likelihoods across all active clusters. Dispatches
through `spatial_ml` so FlatSpatial uses uniform-area log_marginal_likelihood,
IntensitySpatial adds log g(θ̂) to it and LocmixSpatial uses log_marginal_likelihood_locmix.
"""
function _total_spatial_lml(state::CollapsedState)
    total = 0.0
    @inbounds for j in eachindex(state.active)
        if state.active[j]
            total += spatial_ml(state.clusters[j], state.spatial)
        end
    end
    return total
end

"""
    _log_dm_partition(state, N, γ) -> Float64

Log Dirichlet-Multinomial partition prior for the current allocation.

P(z|K) = Γ(Kγ) / [Γ(γ)^K × Γ(N+Kγ)] × ∏_k Γ(n_k + γ)

This prior regularizes the allocation by penalizing the combinatorial
explosion of partitions at higher K.
"""
function _log_dm_partition(state::CollapsedState, N::Int, γ::Float64)
    K = state.n_active
    lp = loggamma(K * γ) - K * loggamma(γ) - loggamma(N + K * γ)
    @inbounds for j in eachindex(state.active)
        if state.active[j]
            lp += loggamma(Float64(state.clusters[j].n) + γ)
        end
    end
    return lp
end

"""
    _log_counts_split(am, K, N, γ, shape, μ, n_a, n_b) -> Float64

Change of `log P(N | K) + log P(z | K, N)`, the count model times the partition prior, when one
of `K` clusters splits into parts of `n_a` and `n_b` localizations.
"""
function _log_counts_split(am::AbstractAllocationModel, K::Int, N::Int, γ::Float64,
                           shape::Float64, μ::Float64, n_a::Int, n_b::Int)
    if am isa DMAllocation && am.gamma === nothing
        # Only here, where the concentration γ is `shape` itself, do the Γ(Kγ)/Γ(N + Kγ) of the
        # partition prior and the Γ(N + K·shape)/Γ(K·shape) of the count model cancel. The
        # product is then one factor p^γ Γ(n + γ)/Γ(γ), p = γ/(γ + μ), per cluster, and the
        # change needs neither K nor N. A fixed `gamma` leaves both in.
        return γ * log(shape / (shape + μ)) + loggamma(n_a + γ) + loggamma(n_b + γ) -
               loggamma(n_a + n_b + γ) - loggamma(γ)
    end
    return _partition_prior_split(am, K, N, γ, n_a, n_b) +
           _log_count_posterior(K + 1, N, shape, μ) - _log_count_posterior(K, N, shape, μ)
end

"""
    _log_target_split(state, N, μ, shape, ρ, K, whole, a, b) -> Float64

Log ratio of the target after to before the cluster `whole`, one of `K`, splits into `a` and
`b`. The other clusters cancel. Split/merge and birth/death both use it; a merge and a death
take its negative.
"""
function _log_target_split(state::CollapsedState, N::Int, μ::Float64, shape::Float64,
                           ρ::Float64, K::Int, whole::CS, a::CS, b::CS) where {CS<:AbstractClusterStats}
    am = state.allocation
    sp = state.spatial
    log_ratio = spatial_ml(a, sp) + spatial_ml(b, sp) - spatial_ml(whole, sp) +
                _log_counts_split(am, K, N, dm_gamma(am, shape), shape, μ, Int(a.n), Int(b.n))
    # Poisson K prior only under flat/IPP spatial models. Under locmix, the NegBin count model
    # + DM partition prior fully specify P(K,z); no separate K prior per docs/math_reference.md.
    if _uses_poisson_k_prior(state)
        # log Poisson(K+1; ρA) - log Poisson(K; ρA) = log(ρA) - log(K+1).
        # ---- K! occupied-label multiplicity correction (K-changing move) ----
        # The coherent Poisson-emitter posterior over K carries the K! labeling factor that
        # the canonical (T1) kernel drops: + log(K+1)! - log K! = + log(K+1), which cancels
        # the prior's own - log(K+1). :locmix (pK ≡ 1) leaves it out by modeling choice
        # (K ≤ N, so a K!-weighted :locmix target would still be proper). EXACT at fixed
        # hyperparameters (no e^{λm} carry-through, which only matters when learning μ/shape/ρ).
        log_ratio += log(ρ) + spatial_log_area(sp)
    end
    return log_ratio
end

# ============================================================================
# Restricted Gibbs sweeps (Jain-Neal improvement for split/merge)
# ============================================================================

"""
    _prob_part_b(log_pred_a, log_pred_b) -> Float64

Probability of part B for a localization with these log predictives in the two parts of a
split, kept off 0 and 1.
"""
@inline function _prob_part_b(log_pred_a::Float64, log_pred_b::Float64)
    max_lp = max(log_pred_a, log_pred_b)
    p_b = exp(log_pred_b - max_lp) / (exp(log_pred_a - max_lp) + exp(log_pred_b - max_lp))
    return clamp(p_b, 1e-300, 1.0 - 1e-300)
end

"""
    _restricted_gibbs_sweep!(is_in_b, cs_a, cs_b, member_indices, loc_precs, grid, γ, track_density)

One restricted MH-Gibbs sweep over non-seed members of a split cluster.
Seeds (positions 1,2) are fixed; members 3..m are proposed proportional
to predictive only, then MH-corrected with DM ratio α = (n_target+γ)/(n_current+γ).

If `track_density=true`, returns the log transition density including
stay-via-rejection terms. Used for the final scan in Jain-Neal proposals.

A member's log predictive in a part is the part's `spatial_ml` with it minus without it. The
part a member neither leaves nor joins keeps its value, here and in the two functions below.

Modifies `is_in_b` in place and returns updated (cs_a, cs_b, log_q).
"""
function _restricted_gibbs_sweep!(is_in_b::Union{BitVector, Vector{Bool}},
                                   cs_a::AbstractClusterStats, cs_b::AbstractClusterStats,
                                   member_indices::Vector{Int},
                                   loc_precs::Vector{<:AbstractLocPrecision},
                                   sp::AbstractSpatialModel, γ::Float64,
                                   track_density::Bool,
                                   am::AbstractAllocationModel=DMAllocation())
    m = length(member_indices)
    log_q = 0.0
    ml_a = spatial_ml(cs_a, sp)
    ml_b = spatial_ml(cs_b, sp)

    for idx in 3:m
        loc_idx = member_indices[idx]
        lp = loc_precs[loc_idx]
        was_in_b = is_in_b[idx]

        # Remove from current sub-cluster
        if was_in_b
            cs_b = remove_loc(cs_b, lp); ml_b = spatial_ml(cs_b, sp)
        else
            cs_a = remove_loc(cs_a, lp); ml_a = spatial_ml(cs_a, sp)
        end

        # Predictive-only proposal weights
        with_a = add_loc(cs_a, lp); ml_with_a = spatial_ml(with_a, sp)
        with_b = add_loc(cs_b, lp); ml_with_b = spatial_ml(with_b, sp)
        q_b = _prob_part_b(ml_with_a - ml_a, ml_with_b - ml_b)

        # Dispatch on allocation model for sampling + density tracking
        n_a = Float64(cs_a.n)
        n_b = Float64(cs_b.n)
        ends_in_b, log_q_step = _restricted_step(am, was_in_b, q_b, n_a, n_b, γ, track_density)
        log_q += log_q_step

        # Update state
        is_in_b[idx] = ends_in_b
        if ends_in_b
            cs_b = with_b; ml_b = ml_with_b
        else
            cs_a = with_a; ml_a = ml_with_a
        end
    end

    return cs_a, cs_b, log_q
end

"""
    _restricted_gibbs_transition_density(start_is_in_b, target_is_in_b, cs_a, cs_b,
                                          member_indices, loc_precs, log_area, γ)

Compute the log transition density of one restricted MH-Gibbs sweep producing
`target_is_in_b` starting from state `(cs_a, cs_b, start_is_in_b)`.

Uses predictive-only proposals with MH correction. Transition density includes
stay-via-rejection terms: P(stay) = q_same + q_other × (1-α).

The "hybrid state" at step j has:
- Members 1..j-1: in their TARGET positions (already transitioned)
- Member j: removed (being processed)
- Members j+1..m: in their START positions (not yet processed)

Does not modify any inputs.
"""
function _restricted_gibbs_transition_density(start_is_in_b::Union{BitVector, Vector{Bool}},
                                               target_is_in_b::Union{BitVector, Vector{Bool}},
                                               cs_a::AbstractClusterStats, cs_b::AbstractClusterStats,
                                               member_indices::Vector{Int},
                                               loc_precs::Vector{<:AbstractLocPrecision},
                                               sp::AbstractSpatialModel, γ::Float64,
                                               am::AbstractAllocationModel=DMAllocation())
    m = length(member_indices)
    m < 3 && return 0.0

    log_q = 0.0
    ml_a = spatial_ml(cs_a, sp)
    ml_b = spatial_ml(cs_b, sp)

    for idx in 3:m
        loc_idx = member_indices[idx]
        lp = loc_precs[loc_idx]
        was_in_b = start_is_in_b[idx]

        # Remove from START position (hybrid state: earlier members already transitioned)
        if was_in_b
            cs_b = remove_loc(cs_b, lp); ml_b = spatial_ml(cs_b, sp)
        else
            cs_a = remove_loc(cs_a, lp); ml_a = spatial_ml(cs_a, sp)
        end

        # Predictive-only proposal weights
        with_a = add_loc(cs_a, lp); ml_with_a = spatial_ml(with_a, sp)
        with_b = add_loc(cs_b, lp); ml_with_b = spatial_ml(with_b, sp)
        q_b = _prob_part_b(ml_with_a - ml_a, ml_with_b - ml_b)

        # DM counts for MH correction
        n_a = Float64(cs_a.n)
        n_b = Float64(cs_b.n)

        # Dispatch on allocation model for transition density
        log_q += _transition_density_step(am, was_in_b, target_is_in_b[idx], q_b, n_a, n_b, γ)

        # Add to TARGET position (building hybrid state for next step)
        if target_is_in_b[idx]
            cs_b = with_b; ml_b = ml_with_b
        else
            cs_a = with_a; ml_a = ml_with_a
        end
    end

    return log_q
end

"""
    _sample_sequential_launch(member_indices, loc_precs, grid, γ)

Sample a launch allocation via sequential predictive-only allocation.
Seeds at positions 1→A, 2→B; remaining members allocated proportional
to predictive only (no DM weighting).

Returns (is_in_b, cs_a, cs_b). Does NOT compute density (it's not needed —
only the final restricted Gibbs scan density enters the MH ratio).
"""
function _sample_sequential_launch(member_indices::Vector{Int},
                                    loc_precs::Vector{<:AbstractLocPrecision},
                                    sp::AbstractSpatialModel, γ::Float64)
    m = length(member_indices)
    is_in_b = falses(m)
    is_in_b[2] = true

    cs_a = add_loc(empty_cluster(loc_precs), loc_precs[member_indices[1]])
    cs_b = add_loc(empty_cluster(loc_precs), loc_precs[member_indices[2]])
    ml_a = spatial_ml(cs_a, sp)
    ml_b = spatial_ml(cs_b, sp)

    for idx in 3:m
        loc_idx = member_indices[idx]
        lp = loc_precs[loc_idx]

        # Predictive-only allocation (no DM weighting)
        with_a = add_loc(cs_a, lp); ml_with_a = spatial_ml(with_a, sp)
        with_b = add_loc(cs_b, lp); ml_with_b = spatial_ml(with_b, sp)
        if rand() < _prob_part_b(ml_with_a - ml_a, ml_with_b - ml_b)
            cs_b = with_b; ml_b = ml_with_b
            is_in_b[idx] = true
        else
            cs_a = with_a; ml_a = ml_with_a
        end
    end

    return is_in_b, cs_a, cs_b
end

# ============================================================================
# Sequential predictive allocation (computable proposal density)
# ============================================================================

"""
    _log_sequential_allocation(member_indices, is_in_b, loc_precs, grid, γ) -> Float64

Compute the log probability of the allocation `is_in_b` under sequential
predictive-only allocation of the members of a parent cluster.

Sequential allocation:
  - member[1] seeds sub-cluster A, member[2] seeds sub-cluster B
  - For j = 3..m: assign member[j] proportional to predictive only (no DM)

Returns the log probability of the given allocation (product of conditional
assignment probabilities for members 3..m).
"""
function _log_sequential_allocation(member_indices::Vector{Int},
                                     is_in_b::AbstractVector{Bool},
                                     loc_precs::Vector{<:AbstractLocPrecision},
                                     sp::AbstractSpatialModel,
                                     γ::Float64)
    m = length(member_indices)
    m < 3 && return 0.0  # Only seeds, no choices

    # Seed: member[1] → A, member[2] → B
    cs_a = add_loc(empty_cluster(loc_precs), loc_precs[member_indices[1]])
    cs_b = add_loc(empty_cluster(loc_precs), loc_precs[member_indices[2]])

    log_q = 0.0
    for idx in 3:m
        loc_idx = member_indices[idx]
        lp = loc_precs[loc_idx]

        # Predictive-only allocation (no DM weighting)
        p_b = _prob_part_b(spatial_pred(cs_a, lp, sp), spatial_pred(cs_b, lp, sp))

        if is_in_b[idx]
            cs_b = add_loc(cs_b, lp)
            log_q += log(p_b)
        else
            cs_a = add_loc(cs_a, lp)
            log_q += log(1.0 - p_b)
        end
    end
    return log_q
end

"""
    _neighbor_pair(locs) -> (i, j)

Draw two localizations that could share an emitter: `i` uniformly, then `j` among the others
with weight `exp(-d²/2)`, where `d²` is their squared distance in units of the variance of
their difference (the weight is 0.5 on average for two localizations of one emitter). `j` is
drawn by rejection; `j = 0` when `length(locs)` draws found none, which happens for an
isolated `i`.

The draw uses the localizations only, never the current grouping, so its probability is the
same for a split and for the merge that undoes it.
"""
function _neighbor_pair(locs::Vector{<:SMLMData.AbstractEmitter})
    N = length(locs)
    i = rand(1:N)
    a = locs[i]
    for _ in 1:N
        j = rand(1:N)
        j == i && continue
        d² = _pair_distance²(a, locs[j])
        u = rand()
        # rand() is a multiple of 2⁻⁵³, so beyond this distance, where the weight is below
        # 2⁻⁵³, only u = 0 can accept: the exponential need not be computed.
        d² > 2 * 53 * log(2) && u > 0 && continue
        u < exp(-d² / 2) && return i, j
    end
    return i, 0
end

# One split/merge attempt per this many emitters expected in the piece. An attempt starts at a
# random localization, so a wrongly split emitter among K gets about n_attempts/2K offers of a
# merge per selection: about 25 in the 500 selections of a default burn-in, whatever K is.
# Simulated pieces of 40 to 100 emitters settled as well with 5, 10 and 20 here.
const _EMITTERS_PER_SM_ATTEMPT = 10

"""
    _n_split_merge(n_locs, μ) -> Int

Split/merge attempts per split/merge selection: one per $(_EMITTERS_PER_SM_ATTEMPT) emitters
expected in the piece (`n_locs / μ`), at least one. It depends on μ, which these moves hold
fixed, and never on the grouping: a number that followed the current K would change the target.
"""
_n_split_merge(n_locs::Int, μ::Float64) =
    max(1, round(Int, n_locs / (_EMITTERS_PER_SM_ATTEMPT * μ)))

"""
    propose_split_merge!(state, locs, μ, shape, ρ; n_restricted_scans=5) -> (Bool, Symbol)

Split/merge move with |ΔK| = 1 (Jain & Neal 2004) on two neighboring localizations.

1. Draw two neighbors `i`, `j` ([`_neighbor_pair`](@ref)). In the same cluster: split it, with
   `i` and `j` as the seeds of the two parts. In different clusters: merge the two.
2. Launch: allocate the other members between the seeds one after another, then
   `n_restricted_scans - 1` restricted Gibbs scans. A split takes one more scan as its
   proposal; a merge needs the density of that scan reaching the present two clusters.
3. Accept/reject. For a split

   log α = Δ_spatial + Δ_partition + Δ_count + Δ_K_prior + Δ_Kfac - log(density of the scan)

   and for the merge that undoes it, minus the same sum.

The pair decides between split and merge and is as likely before the move as after it, so
neither the choice of the pair nor of the direction enters the ratio. Choosing neighbors
matters: with a pair of clusters drawn from all K(K-1)/2, a wrongly split emitter was offered
its merge about twice in K² merge attempts.

Returns (accepted, move_type) where move_type is :split or :merge.
"""
function propose_split_merge!(state::CollapsedState,
                               locs::Vector{<:SMLMData.AbstractEmitter},
                               μ::Float64, shape::Float64, ρ::Float64;
                               n_restricted_scans::Int = 5)
    N = length(locs)
    N < 2 && return false, :split
    i, j = _neighbor_pair(locs)
    j == 0 && return false, :split

    slot_a = state.assignments[i]
    slot_b = state.assignments[j]
    do_split = slot_a == slot_b
    move_type = do_split ? :split : :merge

    loc_precs = state._loc_precs
    sp = state.spatial
    am = state.allocation
    γ = dm_gamma(am, Float64(shape))

    # The seeds first, then the other members in index order: the same list in both directions.
    members = [i, j]
    @inbounds for l in 1:N
        z = state.assignments[l]
        (z == slot_a) | (z == slot_b) || continue
        (l == i || l == j) || push!(members, l)
    end

    launch, launch_a, launch_b = _sample_sequential_launch(members, loc_precs, sp, γ)
    for _ in 1:(n_restricted_scans - 1)
        launch_a, launch_b, _ = _restricted_gibbs_sweep!(launch, launch_a, launch_b,
            members, loc_precs, sp, γ, false, am)
    end

    # in_b: the two-cluster side of the move, proposed by a split and undone by a merge.
    # log_q: the density with which a split produces it.
    if do_split
        in_b = launch
        log_q = if n_restricted_scans > 0
            _restricted_gibbs_sweep!(in_b, launch_a, launch_b,
                members, loc_precs, sp, γ, true, am)[3]
        else
            _log_sequential_allocation(members, in_b, loc_precs, sp, γ)
        end
    else
        in_b = BitVector(state.assignments[l] == slot_b for l in members)
        log_q = if n_restricted_scans > 0
            _restricted_gibbs_transition_density(launch, in_b, launch_a, launch_b,
                members, loc_precs, sp, γ, am)
        else
            _log_sequential_allocation(members, in_b, loc_precs, sp, γ)
        end
    end

    # Statistics of the three clusters involved, summed from their members (no drift).
    cs_a = cs_b = cs_ab = empty_cluster(loc_precs)
    @inbounds for (q, l) in enumerate(members)
        lp = loc_precs[l]
        cs_ab = add_loc(cs_ab, lp)
        if in_b[q]
            cs_b = add_loc(cs_b, lp)
        else
            cs_a = add_loc(cs_a, lp)
        end
    end

    # log of the MH ratio for the split, from K₁ clusters to K₁ + 1; a merge inverts it.
    K₁ = do_split ? state.n_active : state.n_active - 1
    log_split = _log_target_split(state, N, μ, shape, ρ, K₁, cs_ab, cs_a, cs_b) - log_q
    log_α = do_split ? log_split : -log_split
    (log_α >= 0 || rand() < exp(log_α)) || return false, move_type

    if do_split
        new_slot = _find_inactive_slot(state)
        @inbounds for (q, l) in enumerate(members)
            in_b[q] && (state.assignments[l] = Int16(new_slot))
        end
        state.clusters[slot_a] = cs_a
        _activate_cluster!(state, new_slot, cs_b)
    else
        @inbounds for (q, l) in enumerate(members)
            in_b[q] && (state.assignments[l] = slot_a)
        end
        state.clusters[slot_a] = cs_ab
        _deactivate_cluster!(state, slot_b)
    end
    return true, move_type
end

# ============================================================================
# Birth/death moves (incremental K-mixing)
# ============================================================================

"""
    _log_total_weight!(cache, n, state, lp, ref, log_w_ref) -> (n_near, total, log_total)

Weigh the near ones of the first `n` listed clusters for the localization `lp`, given entry
`ref` and its log weight. `log_total` is the log of the summed weights, `total` the sum
divided by the largest weight.
"""
function _log_total_weight!(cache::_ClusterCache, n::Int, state::CollapsedState,
                            lp::AbstractLocPrecision, ref::Int, log_w_ref::Float64)
    n_near = _near_clusters!(cache, n, lp, ref, log_w_ref)
    @inbounds for q in 1:n_near
        i = cache.near[q]
        cache.log_weight[q] = i == ref ? log_w_ref :
            spatial_pred(state.clusters[cache.slots[i]], lp, state.spatial)
    end
    largest, total = _relative_weights!(cache, n_near)
    return n_near, total, largest + log(total)
end

"""
    propose_birth_death!(state, locs, μ, shape, ρ) -> (Bool, Symbol)

Birth/death move for incremental K-mixing.

Birth (K → K+1): pick a random non-sole-occupant loc, detach it as a singleton.
Death (K → K-1): pick a random singleton, absorb it into a cluster with probability
proportional to its predictive there.

MH acceptance:
  log α = Δ_spatial + Δ_partition + Δ_count + Δ_K_prior + Δ_proposal

The target terms involve only the two clusters touched (`_log_target_split`). The state is
changed on acceptance only.

Returns (accepted, move_type) where move_type is :birth or :death.
"""
function propose_birth_death!(state::CollapsedState,
                               locs::Vector{<:SMLMData.AbstractEmitter},
                               μ::Float64, shape::Float64, ρ::Float64)
    N = length(locs)
    K = state.n_active
    loc_precs = state._loc_precs
    clusters = state.clusters
    sp = state.spatial
    cache = state._cache

    # Count singletons (clusters with n=1)
    n_singletons = 0
    @inbounds for j in eachindex(state.active)
        if state.active[j] && clusters[j].n == 1
            n_singletons += 1
        end
    end
    n_eligible = N - n_singletons  # locs in clusters with n ≥ 2

    # Feasibility
    can_birth = n_eligible > 0 && K < N
    can_death = n_singletons > 0 && K > 1

    if !can_birth && !can_death
        return false, :birth
    end

    p_birth = can_birth && can_death ? 0.5 :
              can_birth              ? 1.0 : 0.0

    if rand() < p_birth
        # === BIRTH: K → K+1 ===
        # Pick random non-sole-occupant loc
        target = rand(1:n_eligible)
        chosen_loc = 0
        cnt = 0
        @inbounds for loc_idx in 1:N
            c = Int(state.assignments[loc_idx])
            if c > 0 && state.active[c] && clusters[c].n > 1
                cnt += 1
                if cnt == target
                    chosen_loc = loc_idx
                    break
                end
            end
        end

        old_slot = Int(state.assignments[chosen_loc])
        lp = loc_precs[chosen_loc]
        whole = clusters[old_slot]
        rest = remove_loc(whole, lp)
        single = add_loc(empty_cluster(loc_precs), lp)

        # Forward density: p_birth × (1/N_eligible)
        log_q_fwd = log(p_birth) - log(Float64(n_eligible))

        # Reverse density: death from state x', where the loc is a singleton
        n_sing_x = n_singletons + 1 + (rest.n == 1)
        can_b = (N - n_sing_x) > 0 && K + 1 < N
        p_death_x = can_b ? 0.5 : 1.0

        # Predictive-only absorb weights (must match death forward proposal;
        # DM contribution enters via Δ_partition in MH acceptance)
        n = _list_clusters!(cache, state)
        old = cache.entry[old_slot]
        _set_bound!(cache, old, rest, sp)
        log_w_back = spatial_pred(rest, lp, sp)
        _, _, log_total = _log_total_weight!(cache, n, state, lp, old, log_w_back)
        log_q_rev = log(p_death_x) - log(Float64(n_sing_x)) + log_w_back - log_total

        log_α = _log_target_split(state, N, μ, shape, ρ, K, whole, rest, single) +
                log_q_rev - log_q_fwd
        (log_α >= 0 || rand() < exp(log_α)) || return false, :birth

        clusters[old_slot] = rest
        new_slot = _find_inactive_slot(state)
        _activate_cluster!(state, new_slot, single)
        state.assignments[chosen_loc] = Int16(new_slot)
        return true, :birth
    else
        # === DEATH: K → K-1 ===
        # Pick random singleton
        target = rand(1:n_singletons)
        singleton_slot = 0
        cnt = 0
        @inbounds for j in eachindex(state.active)
            if state.active[j] && clusters[j].n == 1
                cnt += 1
                if cnt == target
                    singleton_slot = j
                    break
                end
            end
        end

        # Find the loc in the singleton
        chosen_loc = 0
        @inbounds for loc_idx in 1:N
            if state.assignments[loc_idx] == singleton_slot
                chosen_loc = loc_idx
                break
            end
        end
        lp = loc_precs[chosen_loc]

        # Predictive-only destination weights (DM enters via Δ_partition in MH)
        n = _list_clusters!(cache, state, singleton_slot)
        ref = _nearest_cluster(cache, n, lp)
        log_w_ref = spatial_pred(clusters[cache.slots[ref]], lp, sp)
        n_near, total, log_total = _log_total_weight!(cache, n, state, lp, ref, log_w_ref)
        q = _draw_near(cache, n_near, total)
        dest_slot = cache.slots[cache.near[q]]
        dest = clusters[dest_slot]
        joined = add_loc(dest, lp)

        # Forward density: p_death × (1/n_singletons) × w(dest)/Σw
        log_q_fwd = log(1.0 - p_birth) - log(Float64(n_singletons)) +
                    cache.log_weight[q] - log_total

        # Reverse density: birth from state x'
        n_sing_x = n_singletons - 1 - (dest.n == 1)
        n_elig_x = N - n_sing_x
        can_d = n_sing_x > 0 && K - 1 > 1
        p_birth_x = can_d ? 0.5 : 1.0          # the joined cluster can always lose a loc
        log_q_rev = log(p_birth_x) - log(Float64(n_elig_x))

        log_α = log_q_rev - log_q_fwd -
                _log_target_split(state, N, μ, shape, ρ, K - 1, joined, dest, clusters[singleton_slot])
        (log_α >= 0 || rand() < exp(log_α)) || return false, :death

        _deactivate_cluster!(state, singleton_slot)
        clusters[dest_slot] = joined
        state.assignments[chosen_loc] = Int16(dest_slot)
        return true, :death
    end
end
