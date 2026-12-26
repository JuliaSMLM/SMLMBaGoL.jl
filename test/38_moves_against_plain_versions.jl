using Test
using SMLMBaGoL
using SMLMData
using Random
const S = SMLMBaGoL
const loggamma = S.loggamma

# The moves keep marginal likelihoods between localizations, leave out clusters too far away to
# matter, and compute only what a proposal changes. Here are the same moves written plainly: the
# state is the vector of labels `z`, every cluster is weighed, every number comes from the
# members of a cluster, and a proposal is judged by the whole target before and after. From the
# same random numbers both must make the same choices, and use up as many of them.

struct Plain{L, P, SP, AM}
    locs::L
    precs::P
    sp::SP
    am::AM
    μ::Float64
    shape::Float64
    ρ::Float64
    scans::Int
    cut::Float64         # planted error of the sweep: drop weights below e^-cut of the largest
    z::Vector{Int}
    perm::Vector{Int}
end

ml(p, members) = S.spatial_ml(foldl(S.add_loc, p.precs[members]; init = S.empty_cluster(p.precs)), p.sp)
members(p, k) = findall(==(k), p.z)
labels(p) = sort(unique(p.z))
gam(p) = p.am isa DMAllocation && p.am.gamma !== nothing ? p.am.gamma : p.shape

function log_target(p)
    N = length(p.z); ks = labels(p); K = length(ks); γ = gam(p)
    n = [length(members(p, k)) for k in ks]
    t = sum(ml(p, members(p, k)) for k in ks) + S._log_count_posterior(K, N, p.shape, p.μ)
    p.am isa DMAllocation && (t += loggamma(K * γ) - loggamma(N + K * γ) + sum(loggamma.(n .+ γ) .- loggamma(γ)))
    p.am isa CategoricalAllocation && (t -= N * log(K))
    # Poisson prior on K without its -log K!, which the K! of the labels cancels
    S._uses_poisson_k_prior(p.sp) && (t += K * log(p.ρ * S.spatial_area(p.sp)))
    return t
end

# `f` changes p.z; keep the change with the Metropolis-Hastings probability.
function propose!(f, p, log_q)
    before = copy(p.z); t = log_target(p)
    f()
    a = log_target(p) - t + log_q
    (a >= 0 || rand() < exp(a)) && return true
    copyto!(p.z, before)
    return false
end

function draw(w)
    u = rand(); c = 0.0
    for k in eachindex(w)
        c += w[k] / sum(w)
        u < c && return k
    end
    return length(w)
end
relative(lw) = exp.(lw .- maximum(lw))
join_weights(p, l, ks) = [(m = setdiff(members(p, k), l); ml(p, vcat(m, l)) - ml(p, m)) for k in ks]

function plain_sweep!(p)
    N = length(p.z)
    for i in N:-1:2
        j = rand(1:i); p.perm[i], p.perm[j] = p.perm[j], p.perm[i]
    end
    ks = labels(p)
    for l in p.perm
        old = p.z[l]
        length(members(p, old)) == 1 && continue
        w = relative(join_weights(p, l, ks))
        w[w .< exp(-p.cut)] .= 0
        new = ks[draw(w)]
        new == old && continue
        n_old = length(members(p, old)) - 1
        α = p.am isa DMAllocation ? min(1, (length(members(p, new)) + gam(p)) / (n_old + gam(p))) : 1.0
        rand() < α && (p.z[l] = new)
    end
end

# Probability of part B for member `q`, given the parts of the others.
function prob_b(p, mem, in_b, q, among)
    others = [r for r in among if r != q]
    a = mem[[r for r in others if !in_b[r]]]; b = mem[[r for r in others if in_b[r]]]
    w = relative([ml(p, vcat(a, mem[q])) - ml(p, a), ml(p, vcat(b, mem[q])) - ml(p, b)])
    α = p.am isa DMAllocation ? min(1, in_b[q] ? (length(a) + gam(p)) / (length(b) + gam(p)) :
                                                 (length(b) + gam(p)) / (length(a) + gam(p))) : 1.0
    return clamp(w[2] / sum(w), 1e-300, 1 - 1e-300), α
end

# One restricted scan from `in_b`: drawn when `to` is nothing, else its density of ending at `to`.
function scan!(p, mem, in_b, to = nothing)
    log_q = 0.0
    for q in 3:length(mem)
        pb, α = prob_b(p, mem, in_b, q, eachindex(mem))
        leave = (in_b[q] ? 1 - pb : pb) * α
        leaves = to === nothing ? ((rand() < pb) != in_b[q] && (α == 1 && !(p.am isa DMAllocation) || rand() < α)) :
                                  to[q] != in_b[q]
        log_q += log(leaves ? leave : 1 - leave)
        leaves && (in_b[q] = !in_b[q])
    end
    return log_q
end

function plain_split_merge!(p)
    N = length(p.z); i = rand(1:N); j = 0
    for _ in 1:N
        c = rand(1:N)
        c == i && continue
        rand() < exp(-S._pair_distance²(p.locs[i], p.locs[c]) / 2) && (j = c; break)
    end
    j == 0 && return false, :split
    a, b = p.z[i], p.z[j]
    mem = vcat(i, j, [l for l in 1:N if p.z[l] in (a, b) && l != i && l != j])
    in_b = [q == 2 for q in eachindex(mem)]
    log_seq = 0.0
    for q in 3:length(mem)
        pb, _ = prob_b(p, mem, in_b, q, 1:q)
        in_b[q] = rand() < pb
        log_seq += log(in_b[q] ? pb : 1 - pb)
    end
    foreach(_ -> scan!(p, mem, in_b), 2:p.scans)
    new = minimum(setdiff(1:N+1, p.z))
    if a == b
        log_q = p.scans > 0 ? scan!(p, mem, in_b) : log_seq
        return propose!(() -> (p.z[mem[in_b]] .= new), p, -log_q), :split
    end
    to = p.z[mem] .== b
    log_q = p.scans > 0 ? scan!(p, mem, in_b, to) :
        sum(q -> (pb = prob_b(p, mem, to, q, 1:q)[1]; log(to[q] ? pb : 1 - pb)), 3:length(mem); init = 0.0)
    return propose!(() -> (p.z[mem] .= a), p, log_q), :merge
end

function plain_birth_death!(p)
    N = length(p.z)
    ones_of() = [k for k in labels(p) if length(members(p, k)) == 1]
    # probability that a birth is tried, and the number of localizations it could detach
    function births()
        n1 = length(ones_of()); K = length(labels(p))
        can_b = n1 < N && K < N; can_d = n1 > 0 && K > 1
        return can_b && can_d ? 0.5 : can_b ? 1.0 : 0.0, N - n1
    end
    pb, n_b = births()
    log_death(l, ks, to) = (lw = join_weights(p, l, ks); lw[findfirst(==(to), ks)] - maximum(lw) - log(sum(relative(lw))))
    if rand() < pb
        l = [q for q in 1:N if length(members(p, p.z[q])) > 1][rand(1:n_b)]
        old = p.z[l]
        rev = log_death(l, labels(p), old)
        p.z[l] = new = minimum(setdiff(1:N+1, p.z))
        rev += log(1 - births()[1]) - log(length(ones_of()))
        p.z[l] = old
        return propose!(() -> (p.z[l] = new), p, rev - log(pb) + log(n_b)), :birth
    end
    s = ones_of(); from = s[rand(1:length(s))]; l = only(members(p, from))
    ks = setdiff(labels(p), from)
    to = ks[draw(relative(join_weights(p, l, ks)))]
    fwd = log(1 - pb) - log(length(s)) + log_death(l, ks, to)
    p.z[l] = to; pb2, n_b2 = births(); p.z[l] = from
    return propose!(() -> (p.z[l] = to), p, log(pb2) - log(n_b2) - fwd), :death
end

const MADE = Set{Tuple{Bool, Symbol}}()          # (accepted, move)

# The number of moves after which the package and the plain version part, or 0 if they never do.
function first_difference(locs, sp, am; moves = 900, scans = 5, ρ_error = 1.0, cut = Inf)
    z = repeat(1:4, inner = cld(length(locs), 4))[1:length(locs)]
    μ, shape, ρ = 7.0, 1.7, 300.0
    state = S.initialize_from_assignments(z, locs; sp, am)
    p = Plain(locs, state._loc_precs, sp, am, μ, shape, ρ, scans, cut, z, collect(1:length(z)))
    for k in 1:moves
        kind = k % 3
        Random.seed!(k)
        r = kind == 0 ? (S.gibbs_allocation_sweep!(state, locs, μ, shape); (true, :sweep)) :
            kind == 1 ? S.propose_split_merge!(state, locs, μ, shape, ρ * ρ_error; n_restricted_scans = scans) :
                        S.propose_birth_death!(state, locs, μ, shape, ρ * ρ_error)
        u = rand()
        Random.seed!(k)
        q = kind == 0 ? (plain_sweep!(p); (true, :sweep)) :
            kind == 1 ? plain_split_merge!(p) : plain_birth_death!(p)
        (r == q && u == rand() && state.assignments == p.z) || return k
        push!(MADE, r)
    end
    @test S._total_spatial_lml(state) ≈ sum(ml(p, members(p, k)) for k in labels(p))
    return 0
end

# Five emitters, one pair of them 2σ apart, one 1 μm away, and a stray localization far from
# all: unequal and correlated uncertainties.
function spots(; skew = true, z = false)
    rng = Xoshiro(4)
    map(enumerate(vcat(repeat([(0.0, 0.0), (0.02, 0.0), (0.1, 0.05), (0.3, 0.3), (1.2, 0.2)], inner = 7), [(0.7, 0.9)]))) do (i, (x, y))
        σx, σy, r = skew ? (0.004 + 0.016rand(rng), 0.004 + 0.016rand(rng), 1.8rand(rng) - 0.9) : (0.01, 0.01, 0.0)
        a, b = randn(rng), randn(rng)
        px, py = x + σx * a, y + σy * (r * a + sqrt(1 - r^2) * b)
        z ? SMLMData.Emitter3DFit{Float64}(px, py, 0.05 * (i % 2) + 0.02randn(rng), 1000.0, 0.0, σx, σy, 0.02, 0.0, 0.0;
                                           σ_xy = r * σx * σy, frame = i) :
            SMLMData.Emitter2DFit{Float64}(px, py, 1000.0, 0.0, σx, σy, 0.0, 0.0; σ_xy = r * σx * σy, frame = i)
    end
end
const FLAT = spots(skew = false)
const SKEW = spots()
const DEEP = spots(z = true)
box_area(locs) = log(S.area(S.UniformSpatialPrior(locs)))
flat(locs) = FlatSpatial(box_area(locs))
ipp(locs) = IntensitySpatial(S.build_intensity_map(locs, S.UniformSpatialPrior(locs); bandwidth = 0.05), length(locs))

const CASES = ((FLAT, flat(FLAT)), (SKEW, flat(SKEW)), (SKEW, ipp(SKEW)), (SKEW, LocmixSpatial(SKEW)),
               (DEEP, flat(DEEP)), (DEEP, ipp(DEEP)))
struct OtherPrior <: S.AbstractSpatialModel end                  # one without a bound of its own
const MOTION = S.motion_spatial(SKEW, 0.01, box_area(SKEW), 18.0, 36.0)

@testset "the moves make the plain version's choices" begin
    settings = ((DMAllocation(), 5), (DMAllocation(), 0), (DMAllocation(0.6), 2),
                (DecoupledAllocation(), 1), (CategoricalAllocation(), 3))
    for (k, (locs, sp)) in enumerate((CASES..., (SKEW, MOTION))), (am, scans) in settings[k in 2:4 ? (1:5) : (1:3)]
        @test first_difference(locs, sp, am; scans) == 0
    end
    @test MADE == Set([(true, :sweep); vec([(a, m) for a in (true, false), m in (:split, :merge, :birth, :death)])])
    # planted errors: a factor 1.05 in the weight of every added emitter, and a sweep that
    # drops clusters it should not
    for (locs, sp) in CASES[2:3]
        @test first_difference(locs, sp, DMAllocation(); moves = 6000, ρ_error = 1.05) > 0
    end
    for (locs, sp) in CASES[2:4]
        @test first_difference(locs, sp, DMAllocation(); cut = 3.0) > 0
    end
end

@testset "clusters left out carry no weight" begin
    left_out = all_weighed = too_tight = 0
    for (locs, sp) in CASES, seed in 0:3
        N = length(locs); rng = Xoshiro(seed)
        z = [cld(i, 7) for i in 1:N]
        seed > 0 && (z[randperm(rng, N)[1:5seed]] .= rand(rng, 1:9, 5seed))      # wide, mixed clusters too
        state = S.initialize_from_assignments(z, locs; sp)
        cache = state._cache
        K = S._list_clusters!(cache, state)
        for lp in state._loc_precs
            log_w = [S.spatial_pred(state.clusters[slot], lp, sp) for slot in cache.slots]
            x, y, s_l, c_l = S._position_bound(lp)
            d² = @. (x - cache.x)^2 + (y - cache.y)^2
            bound(s) = @. c_l + cache.headroom - d² / (2 * (s + cache.spread)) + 1e-6
            @test all(log_w .<= bound(s_l))
            too_tight += any(log_w .> bound(0.0))                                # the test can fail
            for ref in 1:K                                                       # poor references too
                near = cache.near[1:S._near_clusters!(cache, K, lp, ref, log_w[ref])]
                out = setdiff(1:K, near)
                @test ref in near && issorted(near) && all(log_w[out] .< log_w[ref] - 49.9)
                left_out += length(out)
                all_weighed += isempty(out)
            end
            @test S._near_clusters!(cache, K, lp, 0, -Inf) == K                  # no reference
        end
    end
    @test left_out > 0 && all_weighed > 0 && too_tight > 0
    @test 32767 * exp(-S._NEGLIGIBLE) < 2.0^-53
    @test S._position_bound(S.ClusterStats(), FlatSpatial(0.0))[3:4] == (Inf, Inf)
    @test S._position_bound(S.add_loc(S.ClusterStats(), FLAT[1]), OtherPrior())[4] == Inf
end

@testset "count term of a split" begin
    # the closed form for a concentration that follows the shape, against the general one
    for (K, N, n_a, n_b) in ((1, 2, 1, 1), (3, 40, 12, 1), (60, 900, 20, 31)), shape in (0.6, 2.0, 11.0)
        args = (K, N, shape, shape, 9.0, n_a, n_b)
        @test S._log_counts_split(DMAllocation(), args...) ≈
              S._log_counts_split(DMAllocation(shape), args...) atol = 1e-9
    end
end

@testset "moves are type stable and the sweep does not allocate" begin
    for (locs, sp) in (CASES..., (SKEW, MOTION)), am in (DMAllocation(), DecoupledAllocation(), CategoricalAllocation())
        state = S.initialize_from_assignments([cld(i, 7) for i in eachindex(locs)], locs; sp, am)
        @inferred S.propose_split_merge!(state, locs, 7.0, 1.7, 300.0)
        @inferred S.propose_birth_death!(state, locs, 7.0, 1.7, 300.0)
        @inferred S.gibbs_allocation_sweep!(state, locs, 7.0, 1.7)
        @test (@allocated S.gibbs_allocation_sweep!(state, locs, 7.0, 1.7)) == 0
    end
end
