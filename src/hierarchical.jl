# Hierarchical Bayesian updates for BaGoL
#
# Count model: n_j ~ Gamma(shape, scale=μ/shape)
#   - μ = mean locs per emitter
#   - shape = Gamma shape (1=exponential, higher=peaked)

"""
Estimate initial shape from count variance.
CV = 1/√shape → shape = 1/CV²
"""
function estimate_initial_shape(counts::Vector{Int})
    if length(counts) < 5
        return 2.0  # Default
    end

    μ = mean(counts)
    σ = std(counts)

    if μ <= 0 || σ <= 0
        return 2.0
    end

    cv = σ / μ
    shape_est = 1.0 / (cv^2)

    return clamp(shape_est, 0.5, 20.0)
end

# ============================================================================
# Collapsed Gibbs sampler hierarchical updates
# ============================================================================

"""
    _get_collapsed_counts(state::CollapsedState) -> Vector{Int}

Extract counts from active clusters in a collapsed state.
"""
function _get_collapsed_counts(state::CollapsedState)
    counts = Int[]
    for (j, cs) in enumerate(state.clusters)
        state.active[j] || continue
        push!(counts, Int(cs.n))
    end
    return counts
end

"""
    _collapsed_count_loglik(state, dist) -> Float64

Compute sum of logpdf(dist, n) over active cluster counts.
Zero-allocation: iterates directly over clusters without collecting counts.
"""
function _collapsed_count_loglik(state::CollapsedState, dist::UnivariateDistribution)
    ll = 0.0
    @inbounds for (j, cs) in enumerate(state.clusters)
        state.active[j] || continue
        ll += logpdf(dist, Int(cs.n))
    end
    return ll
end

"""
    _collapsed_kn(state; cluster_mask=nothing) -> (K, N)

Number of active (unmasked) clusters `K` and their total localization count `N`.
Used by the shape update when the DM concentration is NOT tied to `shape`
(fixed `gamma`, or `:decoupled`/`:categorical` allocation): then `shape` enters
the target only through the total-count model `P(N|K)=NB(N; K·shape, p)`, so the
per-cluster NB product would inject a spurious `P_DM(γ=shape)` factor.
"""
function _collapsed_kn(state::CollapsedState;
                       cluster_mask::Union{Nothing, BitVector}=nothing)
    K = 0; N = 0
    @inbounds for (j, cs) in enumerate(state.clusters)
        state.active[j] || continue
        (cluster_mask !== nothing && !cluster_mask[j]) && continue
        K += 1; N += Int(cs.n)
    end
    return (K, N)
end

"""
    _update_mu_collapsed(state, μ_current, shape, config) -> Float64

MH update for μ using counts from the current collapsed state.
Returns new μ value. Zero-allocation.
"""
function _update_mu_collapsed(state::CollapsedState, μ_current::Float64,
                               shape::Float64, config::NamedTuple)
    state.n_active == 0 && return μ_current

    μ_proposed = μ_current * exp(randn() * 0.3)
    (μ_proposed < 1.0 || μ_proposed > 500.0) && return μ_current

    p_current = shape / (shape + μ_current)
    p_proposed = shape / (shape + μ_proposed)
    dist_current = NegativeBinomial(shape, p_current)
    dist_proposed = NegativeBinomial(shape, p_proposed)

    log_lik_current = _collapsed_count_loglik(state, dist_current)
    log_lik_proposed = _collapsed_count_loglik(state, dist_proposed)

    prior_dist = Gamma(config.μ_prior_shape, config.μ_prior_scale)
    log_prior_current = logpdf(prior_dist, μ_current)
    log_prior_proposed = logpdf(prior_dist, μ_proposed)

    log_proposal_ratio = log(μ_proposed) - log(μ_current)

    log_accept = (log_lik_proposed - log_lik_current) +
                 (log_prior_proposed - log_prior_current) +
                 log_proposal_ratio

    return log(rand()) < log_accept ? μ_proposed : μ_current
end

"""
    _update_shape_collapsed(state, μ, shape_current, config) -> Float64

MH update for shape using counts from the current collapsed state.
Returns new shape value. Zero-allocation.
"""
function _update_shape_collapsed(state::CollapsedState, μ::Float64,
                                  shape_current::Float64, config::NamedTuple)
    state.n_active == 0 && return shape_current

    shape_proposed = shape_current * exp(randn() * 0.3)
    (shape_proposed < 0.5 || shape_proposed > 50.0) && return shape_current

    # `shape` enters the DM partition prior only when γ is tied to shape (default
    # :dm with gamma=nothing). Then the per-cluster NB product equals P_count·
    # P_DM(γ=shape) up to a shape-constant, so it is the correct shape likelihood.
    # Otherwise (fixed γ, or :decoupled/:categorical) shape enters ONLY via the
    # total-count model P(N|K)=NB(N; K·shape, p); using the per-cluster product
    # there would double-count a spurious P_DM(γ=shape) factor.
    if config.allocation_model === :dm && config.gamma === nothing
        p_current = shape_current / (shape_current + μ)
        p_proposed = shape_proposed / (shape_proposed + μ)
        log_lik_current = _collapsed_count_loglik(state, NegativeBinomial(shape_current, p_current))
        log_lik_proposed = _collapsed_count_loglik(state, NegativeBinomial(shape_proposed, p_proposed))
    else
        K, Ntot = _collapsed_kn(state)
        log_lik_current = logpdf(NegativeBinomial(K * shape_current, shape_current / (shape_current + μ)), Ntot)
        log_lik_proposed = logpdf(NegativeBinomial(K * shape_proposed, shape_proposed / (shape_proposed + μ)), Ntot)
    end

    prior_dist = Gamma(config.shape_prior_shape, config.shape_prior_scale)
    log_prior_current = logpdf(prior_dist, shape_current)
    log_prior_proposed = logpdf(prior_dist, shape_proposed)

    log_proposal_ratio = log(shape_proposed) - log(shape_current)

    log_accept = (log_lik_proposed - log_lik_current) +
                 (log_prior_proposed - log_prior_current) +
                 log_proposal_ratio

    return log(rand()) < log_accept ? shape_proposed : shape_current
end

# ============================================================================
# Conjugate ρ (emitter density) update
# ============================================================================

"""
    _update_rho_collapsed(state, A, config) -> Float64

Conjugate Gamma update for emitter density ρ given one partition.

Prior: ρ ~ Gamma(a, 1/b)  (shape/rate parameterization)
Likelihood: K | ρ ~ Poisson(ρA)
Posterior: ρ | K, A ~ Gamma(a + K, 1/(b + A))

Returns a sample from the posterior.
"""
function _update_rho_collapsed(state::CollapsedState, A::Float64, config::NamedTuple)
    a = config.ρ_prior_shape
    b = config.ρ_prior_rate
    K = state.n_active
    return rand(Gamma(a + K, 1.0 / (b + A)))
end

"""
    _update_rho_collapsed_global!(states, areas, config) -> Float64

Conjugate Gamma update for ρ pooled across all partitions.

The target has per-partition Poisson(ρ A_j) K priors, so
ρ | z ~ Gamma(a + ΣK_j, 1/(b + ΣA_j)). In `run_bagol` with the flat spatial model and
Poisson K prior, the areas are the shares A_j = A_field · n_j / N_all of the analyzed
field (n_j = localizations of partition j including overlap copies, N_all = all input
localizations), used for both the partition's FlatSpatial and its Poisson prior so they
cancel at fixed ρ; ΣA_j is then the exposure and ρ the emitter density.
All active clusters and all partition areas are used, with no overlap masking: halo
copies carry their own area share (overlap masks apply to μ/shape only).
The single-chain path (`run_collapsed_chain`, `_update_rho_collapsed`) is unchanged.

Posterior: ρ | {K_j}, {A_j} ~ Gamma(a + ΣK_j, 1/(b + ΣA_j))
"""
function _update_rho_collapsed_global!(states::AbstractVector{<:CollapsedState},
                                       areas::Vector{Float64},
                                       config::NamedTuple)
    shape, rate = _rho_posterior_params(states, areas, config)
    return rand(Gamma(shape, 1.0 / rate))
end

# (shape, rate) = (a + ΣK_j, b + ΣA_j) of the pooled ρ posterior.
function _rho_posterior_params(states::AbstractVector{<:CollapsedState},
                               areas::Vector{Float64},
                               config::NamedTuple)
    a = config.ρ_prior_shape
    b = config.ρ_prior_rate
    total_K = sum(s.n_active for s in states)
    total_A = sum(areas)
    return (a + total_K, b + total_A)
end

"""
    _add_cluster_sizes!(counts, state, mask) -> counts

Add the state's active clusters to a histogram of cluster sizes, `counts[n]` = clusters of `n`
localizations. `mask` (one flag per cluster slot, or `nothing`) leaves clusters out.
"""
function _add_cluster_sizes!(counts::Vector{Int}, state::CollapsedState,
                             mask::Union{Nothing, BitVector})
    @inbounds for (j, cs) in enumerate(state.clusters)
        (state.active[j] && (mask === nothing || mask[j])) || continue
        n = Int(cs.n)
        while length(counts) < n
            push!(counts, 0)
        end
        counts[n] += 1
    end
    return counts
end

"""
    _cluster_sizes(states, cluster_masks) -> Vector{Int}

Histogram of cluster sizes pooled over all partitions. The count likelihood of a whole field
is then a sum over the sizes that occur, some tens of terms, instead of one over all clusters.
The terms are added in another order, so the likelihood agrees to rounding.
"""
function _cluster_sizes(states::AbstractVector{<:CollapsedState},
                        cluster_masks::Union{Nothing, Vector{BitVector}})
    counts = Int[]
    for (i, s) in enumerate(states)
        _add_cluster_sizes!(counts, s, cluster_masks === nothing ? nothing : cluster_masks[i])
    end
    return counts
end

"""Σ logpdf(NB(shape, shape/(shape + μ)), n) over the clusters of a size histogram."""
function _sizes_loglik(counts::Vector{Int}, shape::Float64, μ::Float64)
    dist = NegativeBinomial(shape, shape / (shape + μ))
    ll = 0.0
    for (n, m) in enumerate(counts)
        m > 0 && (ll += m * logpdf(dist, n))
    end
    return ll
end

"""
    _hyper_walk(loglik, x, lo, hi, prior_dist, scale; n_steps, adapt) -> (x, scale)

`n_steps` multiplicative random-walk MH steps for one positive hyperparameter in `[lo, hi]`.

The conditional posterior is tight when there are many clusters, so a large fixed scale
rejects almost everything (stepwise, stuck behaviour): `adapt` tunes the scale.
"""
function _hyper_walk(loglik, x::Float64, lo::Float64, hi::Float64,
                     prior_dist::UnivariateDistribution, scale::Float64;
                     n_steps::Int, adapt::Bool)
    # The current log-lik is kept across steps; only the proposal's is computed.
    ll_cur = loglik(x); lp_cur = logpdf(prior_dist, x)
    n_acc = 0
    for _ in 1:n_steps
        x_prop = x * exp(randn() * scale)
        (x_prop < lo || x_prop > hi) && continue
        ll_prop = loglik(x_prop); lp_prop = logpdf(prior_dist, x_prop)
        if log(rand()) < (ll_prop - ll_cur) + (lp_prop - lp_cur) + (log(x_prop) - log(x))
            x = x_prop; ll_cur = ll_prop; lp_cur = lp_prop; n_acc += 1
        end
    end
    # Robbins-Monro-style scale adaptation toward ~30% acceptance, BURN-IN ONLY (finite
    # adaptation → post-burn-in chain is fixed-scale MH, so ergodicity is preserved).
    new_scale = adapt ? clamp(scale * exp(0.5 * (n_acc / n_steps - 0.3)), 0.002, 1.0) : scale
    return (x, new_scale)
end

"""
    _update_mu_collapsed_global!(states, μ_current, shape, config, scale; cluster_masks=nothing)
        -> (μ, scale)

Global MH update for μ using pooled counts across all collapsed partition states.
If `cluster_masks` is provided (Vector{BitVector}), only clusters where
`cluster_masks[i][j] == true` contribute (excludes clusters with overlap locs).
"""
function _update_mu_collapsed_global!(states::AbstractVector{<:CollapsedState},
                                      μ_current::Float64, shape::Float64,
                                      config::NamedTuple, scale::Float64;
                                      cluster_masks::Union{Nothing, Vector{BitVector}}=nothing,
                                      n_steps::Int=50, adapt::Bool=false)
    counts = _cluster_sizes(states, cluster_masks)
    isempty(counts) && return (μ_current, scale)
    return _hyper_walk(m -> _sizes_loglik(counts, shape, m), μ_current, 1.0, 500.0,
                       Gamma(config.μ_prior_shape, config.μ_prior_scale), scale; n_steps, adapt)
end

"""
    _update_shape_collapsed_global!(states, μ, shape_current, config, scale; cluster_masks=nothing)
        -> (shape, scale)

Global MH update for shape using pooled counts across all collapsed partition states.
If `cluster_masks` is provided (Vector{BitVector}), only clusters where
`cluster_masks[i][j] == true` contribute (excludes clusters with overlap locs).
"""
function _update_shape_collapsed_global!(states::AbstractVector{<:CollapsedState},
                                         μ::Float64, shape_current::Float64,
                                         config::NamedTuple, scale::Float64;
                                         cluster_masks::Union{Nothing, Vector{BitVector}}=nothing,
                                         n_steps::Int=50, adapt::Bool=false)
    counts = _cluster_sizes(states, cluster_masks)
    isempty(counts) && return (shape_current, scale)
    prior_dist = Gamma(config.shape_prior_shape, config.shape_prior_scale)
    # See _update_shape_collapsed: only when γ is tied to shape does the per-cluster
    # NB product give the correct shape likelihood; otherwise shape enters solely
    # through each partition's total-count model NB(N_i; K_i·shape, p).
    if config.allocation_model === :dm && config.gamma === nothing
        return _hyper_walk(sh -> _sizes_loglik(counts, sh, μ), shape_current, 0.5, 50.0,
                           prior_dist, scale; n_steps, adapt)
    end
    totals = [_collapsed_kn(s; cluster_mask = cluster_masks === nothing ? nothing : cluster_masks[i])
              for (i, s) in enumerate(states)]
    filter!(t -> t[1] > 0, totals)
    totals_loglik(sh) = sum(logpdf(NegativeBinomial(K * sh, sh / (sh + μ)), N) for (K, N) in totals)
    return _hyper_walk(totals_loglik, shape_current, 0.5, 50.0, prior_dist, scale; n_steps, adapt)
end
