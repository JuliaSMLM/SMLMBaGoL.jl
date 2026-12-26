using Test
using SMLMBaGoL
using SMLMData
using SMLMSim
using Random
using Statistics
using Logging

# The search for the extra localization error when there is little data: the distance it
# minimizes, and its confidence interval.

const B = SMLMBaGoL
const E2 = SMLMData.Emitter2DFit{Float64}

"""Kolmogorov-Smirnov distance by its definition: the largest gap on either side of every value."""
function gap(cdf, z)
    n = length(z)
    maximum(max(abs(count(<=(v), z) / n - cdf(v)), abs(count(<(v), z) / n - cdf(v))) for v in z)
end

"""Molecules at random places, 10 localizations each: 5 nm reported, 4 nm more in truth."""
function small_field(seed, n_molecules, width; σ = 0.005, τ = 0.004, photons = 1000.0)
    Random.seed!(seed)
    sites = [(1 + width * rand(), 1 + width * rand()) for _ in 1:n_molecules]
    truth = [E2(x, y, photons, 0.0, 0.0, 0.0, 0.0, 0.0; frame = f, track_id = i)
             for (i, (x, y)) in enumerate(sites) for f in 1:10]
    smld = SMLMData.BasicSMLD(truth, SMLMData.IdealCamera(1:64, 1:64, 0.1), 10, 1)
    seen = SMLMSim.apply_noise(SMLMSim.apply_noise(smld, τ * sqrt(photons)), σ * sqrt(photons))
    reported = [E2(e.x, e.y, photons, 0.0, σ, σ, 0.0, 0.0; frame = e.frame, track_id = e.track_id)
                for e in seen.emitters]
    return SMLMData.BasicSMLD(reported, smld.camera, 10, 1)
end

@testset "distance from the expected distribution, both sides of each step" begin
    # One pair 10 nm apart, 3 nm each: F = 1 - exp(-100/36) lies 0.94 above the empty side.
    @test B._ks_rayleigh1([10.0], [18.0], 0.0, 1:1) ≈ 1 - exp(-100 / 36)
    @test B._ks_halfnormal([10.0], [18.0], 0.0, 1:1) ≈ B._halfnormal_cdf(10 / sqrt(18))
    Random.seed!(1)
    rayleigh(z) = 1 - exp(-z^2 / 2)
    for n in (1, 2, 5, 40, 300), scale in (0.5, 1.0, 2.0)
        d = scale .* sqrt.(-2 .* log.(rand(n)))
        @test B._ks_rayleigh1(d, ones(n), 0.0, 1:n) ≈ gap(rayleigh, d)
        x = scale .* randn(n)
        @test B._ks_halfnormal(x, ones(n), 0.0, 1:n) ≈ gap(B._halfnormal_cdf, abs.(x))
    end
    # The band near the top: all values too large, so the gap is on the lower side
    d = 2 .* sqrt.(-2 .* log.(1 .- ((1:100) .- 0.5) ./ 100))
    low = maximum(rayleigh(d[i]) - (i - 1) / 100 for i in 85:99)
    @test B._ks_rayleigh1_tail(d, ones(100), 0.0, 1:100) ≈ low
end

@testset "ten pairs do not give too small an extra error" begin
    Random.seed!(8)
    found = map(1:300) do _
        s2 = fill(2 * 5.0^2, 10)
        d = sqrt.(s2 .+ 2 * 4.0^2) .* sqrt.(-2 .* log.(rand(10)))
        B._mstep_rb_ext(d, s2, collect(0:0.1:14.0), 1:10; cap_nm = 50.0).m
    end
    @test abs(mean(found) - 4) < 0.4                     # 3.2 when only one side was compared
end

@testset "no interval from a field that gives too few blocks" begin
    kw = (; n_iterations = 500, burn_in = 250, max_steps = 4)
    small = small_field(9, 4, 0.5)
    f = @test_logs (:warn, r"no confidence interval.*block_um") match_mode = :any estimate_se_adjust(
        small; kw...)
    @test isfinite(f.tau_hat_um)
    @test f.n_blocks < 5
    @test isnan(f.ci_lo_um) && isnan(f.ci_hi_um)
    # Smaller blocks, still wider than a molecule, give one
    g = with_logger(() -> estimate_se_adjust(small_field(9, 12, 0.9); block_um = 0.2, kw...), NullLogger())
    @test g.n_blocks >= 5
    @test g.ci_lo_um < g.ci_hi_um
    # Not asked for: no interval and no word about it
    h = @test_logs min_level = Logging.Warn match_mode = :all estimate_se_adjust(
        small_field(2, 4, 0.5); n_boot = 0, g_start_um = 0.03, kw...)
    @test isnan(h.ci_lo_um)
end

"""`n` localizations of one molecule at each site, σ right up to an extra error τ, unequal σ."""
function right_field(seed, sites, n, σ; τ = 0.0, photons = 1000.0)
    Random.seed!(seed)
    truth = [E2(x, y, photons / (0.7 + 0.6rand())^2, 0.0, 0.0, 0.0, 0.0, 0.0; frame = f, track_id = i)
             for (i, (x, y)) in enumerate(sites) for f in 1:n]
    smld = SMLMData.BasicSMLD(truth, SMLMData.IdealCamera(1:64, 1:64, 0.1), n, 1)
    seen = SMLMSim.apply_noise(smld, σ * sqrt(photons))
    τ == 0 && return seen
    more = [E2(e.x, e.y, photons, 0.0, 0.0, 0.0, 0.0, 0.0; frame = e.frame, track_id = e.track_id)
            for e in seen.emitters]
    moved = SMLMSim.apply_noise(SMLMData.BasicSMLD(more, smld.camera, n, 1), τ * sqrt(photons))
    both = [E2(m.x, m.y, e.photons, 0.0, e.σ_x, e.σ_y, 0.0, 0.0; frame = e.frame, track_id = e.track_id)
            for (m, e) in zip(moved.emitters, seen.emitters)]
    return SMLMData.BasicSMLD(both, smld.camera, n, 1)
end

@testset "probability of the scatter within the groups by chance" begin
    # Two localizations: the squared distance over the summed variances is chi-square with 2
    # degrees of freedom per axis pair, P = exp(-d²/2) for d in units of the pair's σ.
    pair = [E2(3.0, 5.0, 1.0, 0.0, 0.003, 0.003, 0.0, 0.0), E2(3.01, 5.0, 1.0, 0.0, 0.004, 0.004, 0.0, 0.0)]
    @test B._chance_of_scatter(pair, [[1, 2]]; extra = 0.0) ≈ exp(-(0.01 / 0.005)^2 / 2)
    # An extra error adds to each variance, and 5 nm is allowed for
    @test B._chance_of_scatter(pair, [[1, 2]]; extra = 0.002) ≈ exp(-0.01^2 / (0.005^2 + 2 * 0.002^2) / 2)
    @test B._chance_of_scatter(pair, [[1, 2]]) == B._chance_of_scatter(pair, [[1, 2]]; extra = 0.005)
    # Correlated σ: the full covariance counts, not the axes alone
    C = [9.0e-6 6.0e-6; 6.0e-6 1.6e-5]; u = [0.004, -0.007]
    bent = [E2(1.0, 1.0, 1.0, 0.0, 0.003, 0.004, 0.0, 0.0; σ_xy = 6.0e-6),
            E2(1.0 + u[1], 1.0 + u[2], 1.0, 0.0, 0.003, 0.004, 0.0, 0.0; σ_xy = 6.0e-6)]
    @test B._chance_of_scatter(bent, [[1, 2]]; extra = 0.0) ≈ exp(-(u' * ((2C) \ u)) / 2)
    @test B._chance_of_scatter(pair, [[1], [2]]) == 1.0
    # Right groups and a true extra error of 5 nm: every probability is equally likely
    p = map(1:2000) do seed
        smld = right_field(seed, [(5.0, 5.0), (6.0, 6.0)], 4, 0.01; τ = 0.005)
        B._chance_of_scatter(smld.emitters, [collect(1:4), collect(5:8)])
    end
    @test maximum(abs.(sort(p) .- ((1:2000) .- 0.5) ./ 2000)) < 1.95 / sqrt(2000)     # 0.1% level
end

@testset "a small field does not stop the default configuration by chance" begin
    # σ is right, or misses an extra error of 4 or 5 nm. The search misses its 8 nm start by
    # chance in many of these runs; they stopped with an error (more than 10 pairs) or went on
    # without a correction, which left molecules split.
    cfg = BaGoLConfig(n_iterations = 300, burn_in = 150, verbose = false, posterior_pixel_size = 0.0)
    fields = [seed -> right_field(seed, [(1.0, 1.0)], 6, 0.015),
              seed -> right_field(seed, [(1.0, 1.0), (1.4, 1.0)], 10, 0.015),
              seed -> right_field(seed, [(1.0, 1.0)], 2, 0.005; τ = 0.004),
              seed -> right_field(seed, [(1.0, 1.0)], 5, 0.003; τ = 0.005)]
    for (make, truth) in zip(fields, (1, 2, 1, 1))
        missed = right = 0
        for seed in 1:20
            logger = TestLogger(min_level = Logging.Warn)
            result, d = with_logger(() -> run_bagol(make(seed), cfg), logger)
            right += length(result.emitters) == truth
            if any(l -> occursin("too little data to measure", l.message), logger.logs)
                missed += 1
                @test d.se_adjust == (0.008, 0.008)
            end
        end
        @test missed > 0
        @test right >= 18
    end
end
