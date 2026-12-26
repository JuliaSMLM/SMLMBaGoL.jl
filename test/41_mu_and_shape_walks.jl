using Test
using SMLMBaGoL
using SMLMData
using Random
const S = SMLMBaGoL
const NB(r, μ, shape) = S.NegativeBinomial(r, shape / (shape + μ))

# The random walks of μ and of the shape take the likelihood from a histogram of cluster sizes.
# Here is the walk with the likelihood summed over the clusters themselves: from the same random
# numbers, the same values.
function plain_walk(loglik, x, lo, hi, prior, scale; adapt)
    target(y) = loglik(y) + S.logpdf(prior, y)
    accepted = 0
    for _ in 1:50
        y = x * exp(scale * randn())
        lo <= y <= hi || continue
        log(rand()) < target(y) - target(x) + log(y / x) && (x = y; accepted += 1)
    end
    return x, adapt ? clamp(scale * exp((accepted / 50 - 0.3) / 2), 0.002, 1.0) : scale
end

@testset "μ and shape follow the plain walk" begin
    rng = Xoshiro(9)
    states = map(1:12) do _
        N = rand(rng, 30:80)
        locs = [SMLMData.Emitter2DFit{Float64}(rand(rng), rand(rng), 1000.0, 0.0, 0.01, 0.01, 0.0, 0.0) for _ in 1:N]
        S.initialize_from_assignments(rand(rng, [1, 2, 3, 5, 8, 9], N), locs; sp = S.FlatSpatial(0.0))      # empty slots too
    end
    masks = [BitVector(rand(rng, Bool, length(s.active))) for s in states]
    masks[3] .= false                                                         # a partition without any
    sizes(m) = [[Int(cs.n) for (j, cs) in enumerate(s.clusters) if s.active[j] && (m === nothing || m[i][j])]
                for (i, s) in enumerate(states)]
    prior = S.Gamma(2.0, 3.0)
    config(am, gamma) = (; μ_prior_shape = 2.0, μ_prior_scale = 3.0, shape_prior_shape = 2.0, shape_prior_scale = 3.0,
                           allocation_model = am, gamma)
    changed = 0
    for seed in 1:20, m in (nothing, masks), (am, gamma) in ((:dm, nothing), (:dm, 1.5), (:decoupled, nothing), (:categorical, nothing))
        n = sizes(m)
        per_cluster(shape, μ) = sum(S.logpdf(NB(shape, μ, shape), k) for part in n for k in part)
        per_part(shape, μ) = sum(S.logpdf(NB(length(part) * shape, μ, shape), sum(part)) for part in n if !isempty(part))
        kw = (; cluster_masks = m, adapt = isodd(seed))
        Random.seed!(seed); got = S._update_mu_collapsed_global!(states, 9.0, 2.0, config(am, gamma), 0.1; kw...)
        Random.seed!(seed); want = plain_walk(x -> per_cluster(2.0, x), 9.0, 1.0, 500.0, prior, 0.1; kw.adapt)
        @test got == want
        shape_lik = am === :dm && gamma === nothing ? per_cluster : per_part
        Random.seed!(seed); got = S._update_shape_collapsed_global!(states, 9.0, 2.0, config(am, gamma), 0.1; kw...)
        Random.seed!(seed); want = plain_walk(x -> shape_lik(x, 9.0), 2.0, 0.5, 50.0, prior, 0.1; kw.adapt)
        @test got == want
        # planted error: the other likelihood
        Random.seed!(seed); wrong = plain_walk(x -> (shape_lik === per_part ? per_cluster : per_part)(x, 9.0), 2.0, 0.5, 50.0, prior, 0.1; kw.adapt)
        changed += got != wrong
    end
    @test changed > 100
    none = [falses(length(s.active)) for s in states]
    @test S._update_mu_collapsed_global!(states, 9.0, 2.0, config(:dm, nothing), 0.1; cluster_masks = none) == (9.0, 0.1)
    @test S._update_shape_collapsed_global!(states, 9.0, 2.0, config(:dm, nothing), 0.1; cluster_masks = none) == (2.0, 0.1)

    # an active slot without localizations counts as a cluster of size 0
    s = deepcopy(states[1]); s.clusters[findfirst(s.active)] = ClusterStats()
    n = [Int(cs.n) for (j, cs) in enumerate(s.clusters) if s.active[j]]
    @test 0 in n
    @test S._sizes_loglik(S._cluster_sizes([s], nothing), 2.0, 9.0) ≈ sum(S.logpdf(NB(2.0, 9.0, 2.0), k) for k in n)
end

@testset "tasks of the extra-error search" begin
    # each holds arrays the size of the pairs: at most 8, on any number of threads
    @test S._n_grid_tasks(401, 10^6, 64) == 8
    @test S._n_grid_tasks(401, 10^6, 4) == 4
    @test S._n_grid_tasks(3, 10^6, 64) == 3
    @test S._n_grid_tasks(401, 999, 64) == 1
    started = Threads.Atomic{Int}(0)
    S._over_grid((task, n_tasks) -> Threads.atomic_add!(started, 1), 401, 10^6)
    @test started[] == min(8, Threads.nthreads())
end
