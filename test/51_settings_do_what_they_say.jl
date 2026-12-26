using Test
using SMLMBaGoL
using SMLMData
using Random
using Logging

# Settings that were ignored, or did something else, without a word.

const E2 = SMLMData.Emitter2DFit{Float64}
loc(x, y, σ; frame = 1, dataset = 1) =
    E2(x, y, 1000.0, 0.0, σ, σ, 0.0, 0.0; frame = frame, dataset = dataset)
region(n, width, σ) = [loc(1 + width * rand(), 1 + width * rand(), σ) for _ in 1:n]
data(locs) = SMLMData.BasicSMLD(locs, SMLMData.IdealCamera(1:64, 1:64, 0.1), 100, 1)
const SHORT = (; n_iterations = 200, burn_in = 100)

@testset "a learned shape starts where it can move" begin
    Random.seed!(10)
    sim = simulate_nmer_grid(n_per_cluster = 1, cluster_diameter = 0.001, grid_nx = 6, grid_ny = 6,
                             grid_spacing = 0.3, mean_count = 10.0)
    @test sim.count_params.shape == 1000.0
    kw = (; μ = sim.count_params.μ, shape = sim.count_params.shape, n_iterations = 1000,
          burn_in = 500, posterior_pixel_size = 0.0)
    _, d = run_bagol(sim.smld; kw...)
    @test d.final_shape <= 50
    @test length(unique(d.convergence_trace.shape)) > 1
    _, d = run_bagol(sim.smld; learn_distribution = :mu, kw...)
    @test d.final_shape == 1000.0                       # a fixed shape is taken as given
    chain = run_collapsed_chain(sim.smld.emitters[1:20]; shape = 1000.0, n_iterations = 500, burn_in = 100)
    @test chain.shape <= 50
end

@testset "a learned mean starts where it can move" begin
    Random.seed!(10)
    sim = simulate_nmer_grid(n_per_cluster = 1, cluster_diameter = 0.001, grid_nx = 6, grid_ny = 6,
                             grid_spacing = 0.3, mean_count = 10.0)
    kw = (; n_iterations = 1000, burn_in = 500, posterior_pixel_size = 0.0)
    for μ in (0.1, 5000.0)
        _, d = run_bagol(sim.smld; μ, kw...)
        @test 5 < d.final_μ < 20
        _, d = run_bagol(sim.smld; μ, learn_distribution = :shape, kw...)
        @test d.final_μ == μ                            # a fixed mean is taken as given
    end
    chain = run_collapsed_chain(sim.smld.emitters[1:20]; μ_prior_scale = 2500.0, n_iterations = 500, burn_in = 100)
    @test chain.μ <= 500
end

@testset "a corrected data set is marked, and corrected once" begin
    cam = SMLMData.IdealCamera(1:32, 1:32, 0.1)
    raw = SMLMData.BasicSMLD([E2(1.0, 1.0 + 0.01i, 1000.0, 0.0, 0.003, 0.003, 0.0, 0.0) for i in 0:1],
                             cam, 10, 1, Dict{String, Any}("name" => "test"))
    once = apply_se_adjust(raw, 0.004)
    @test all(e -> e.σ_x ≈ 0.005 && e.σ_y ≈ 0.005, once.emitters)
    @test once.metadata["sigma_corrected"] === true && once.metadata["name"] == "test"
    @test !haskey(raw.metadata, "sigma_corrected")
    twice = @test_logs (:warn, r"already σ-corrected") apply_se_adjust(once, 0.004)
    @test all(e -> e.σ_x ≈ 0.005, twice.emitters)
    @test apply_se_adjust(raw, 0.0) === raw
    kw = (; n_iterations = 50, burn_in = 20, posterior_pixel_size = 0.0)
    _, d = @test_logs (:warn, r"already σ-corrected") run_bagol(once; se_adjust = 0.004, kw...)
    @test d.se_adjust === nothing
    @test_throws ArgumentError estimate_se_adjust(once)
    forced = with_logger(() -> apply_se_adjust(once, 0.004; force_se_adjust = true), NullLogger())
    @test all(e -> e.σ_x ≈ sqrt(0.005^2 + 0.004^2), forced.emitters)
end

@testset "partition_sigma = Inf keeps all localizations together" begin
    Random.seed!(12)
    whole, skipped = partition_locs(region(1500, 3.0, 0.010); partition_sigma = Inf)
    @test length(whole) == 1 && isempty(skipped)
    @test length(only(whole).locs) == 1500 && !any(only(whole).is_overlap)
end

@testset "skip_size leaves out regions of at least that size" begin
    Random.seed!(12)
    locs = region(600, 0.3, 0.010)
    kept, skipped = partition_locs(locs; skip_size = 500)
    @test isempty(kept) && length(only(skipped).locs) == 600
    @test length(only(partition_locs(locs; skip_size = 601)[1]).locs) == 600
end

@testset "one bound of the image is enough" begin
    Random.seed!(13)
    smld = data(region(30, 0.2, 0.005))
    kw = (; posterior_pixel_size = 0.002, SHORT...)
    covers(edges, (lo, hi)) = first(edges) ≈ lo && hi - 1e-9 <= last(edges) < hi + 0.0021
    full = run_bagol(smld; kw...)[2].posterior_image
    x_only = run_bagol(smld; posterior_xlim = (1.05, 1.10), kw...)[2].posterior_image
    @test covers(x_only.edges_x, (1.05, 1.10))
    @test extrema(x_only.edges_y) == extrema(full.edges_y)
    y_only = run_bagol(smld; posterior_ylim = (1.05, 1.10), kw...)[2].posterior_image
    @test extrema(y_only.edges_x) == extrema(full.edges_x)
    @test covers(y_only.edges_y, (1.05, 1.10))
end

@testset "localizations of all data sets are one recording" begin
    # As documented: the same place in two data sets is one emitter seen twice
    Random.seed!(3)
    smld = SMLMData.BasicSMLD([loc(1.0, 1.0, 0.005), loc(1.0, 1.0, 0.005; dataset = 2)],
                              SMLMData.IdealCamera(1:64, 1:64, 0.1), 100, 2)
    result, _ = run_bagol(smld; μ = 10.0, learn_distribution = false, n_iterations = 1000,
                          burn_in = 500, posterior_pixel_size = 0.0)
    @test length(result.emitters) == 1
    @test only(result.emitters).σ_x ≈ 0.005 / sqrt(2)
end

@testset "the README's first example runs as printed" begin
    readme = read(joinpath(pkgdir(SMLMBaGoL), "README.md"), String)
    section = readme[first(findfirst("## Quick Start", readme)):end]
    code = match(r"```julia\n(.*?)```"s, section).captures[1]
    Random.seed!(1)
    @test include_string(Module(), code) isa Any
end
