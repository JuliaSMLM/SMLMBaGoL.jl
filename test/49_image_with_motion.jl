using Test
using SMLMBaGoL
using SMLMData
using Random

# With motion = :linear the posterior image shows what the list of emitters says: where each
# molecule is at mid-run, as widely as that is known.

const E2 = SMLMData.Emitter2DFit{Float64}
loc(x, y, σ, frame) = E2(x, y, 1000.0, 0.0, σ, σ, 0.0, 0.0; frame = frame)

"""The emitter nearest (1, 1) μm and the image's mean and width along x there (μm)."""
function run_with_motion(locs)
    smld = SMLMData.BasicSMLD(locs, SMLMData.IdealCamera(1:32, 1:32, 0.1), 1001, 1)
    window = (0.95, 1.05)
    result, d = run_bagol(smld; motion = :linear, motion_sigma = 0.010, n_iterations = 1000,
        burn_in = 500, posterior_pixel_size = 0.0005, posterior_xlim = window, posterior_ylim = window)
    e = argmin(e -> hypot(e.x - 1, e.y - 1), result.emitters)
    centers = (d.posterior_image.edges_x[1:end-1] .+ d.posterior_image.edges_x[2:end]) ./ 2
    w = vec(sum(d.posterior_image.image; dims = 2)) ./ sum(d.posterior_image.image)
    @test sum(d.posterior_image.image) > 499          # one emitter or more in 500 iterations: no loss
    mean_x = sum(w .* centers)
    return e, mean_x, sqrt(sum(w .* (centers .- mean_x) .^ 2))
end

@testset "image and emitters agree with motion" begin
    far = loc(2.0, 2.0, 0.002, 1001)                # fixes the run's length
    # Seen once, in the first frame: 2 nm there, and half the 10 nm a run may move
    Random.seed!(5)
    e, mean_x, width = run_with_motion([loc(1.0, 1.0, 0.002, 1), far])
    @test e.σ_x ≈ hypot(0.002, 0.005) rtol = 1e-3
    @test abs(mean_x - e.x) < 0.0005
    @test abs(width - e.σ_x) < 0.0005
    # Moves 10 nm over the run and is seen in its first 30 %: at 1.0 μm at mid-run
    Random.seed!(6)
    early = [loc(1 + 0.010 * ((k - 1) / 1000 - 0.5) + 0.002randn(), 1 + 0.002randn(), 0.002, k)
             for k in 1:20:300]
    e, mean_x, width = run_with_motion([early; far])
    @test abs(mean_x - e.x) < 0.0005
    @test abs(width - e.σ_x) < 0.0005
    @test abs(mean_x - 1) < 3width
end

@testset "a chain's own emitters and distances use the motion too" begin
    Random.seed!(6)
    locs = [[loc(1 + 0.010 * ((k - 1) / 1000 - 0.5) + 0.002randn(), 1 + 0.002randn(), 0.002, k)
             for k in 1:20:300]; loc(1.06, 1.0, 0.002, 1001)]
    distances = NNDistHist(max_dist = 0.1, n_bins = 1000)
    chain = run_collapsed_chain(locs; motion = :linear, motion_sigma = 0.010, n_iterations = 400,
        burn_in = 200, accumulators = AbstractAccumulator[distances])
    sp = chain.state.spatial
    precs = SMLMBaGoL.precompute_loc_precisions(locs, sp)
    expected = SMLMBaGoL.motion_emitter_params(precs, sp.Λv, chain.state.assignments)
    found = SMLMBaGoL.extract_emitters(chain.state, locs)
    @test length(found) == length(expected)
    for (μ̂, _, Σ, _, n) in expected
        @test any(e -> e.photons == n && e.x ≈ μ̂[1] && e.y ≈ μ̂[2] && e.σ_x ≈ sqrt(Σ[1, 1]), found)
    end
    # Two emitters: the image's distance between them is that of the positions at mid-run
    pair = [loc(1.0, 1.0, 0.002, 1), loc(1.004, 1.0, 0.002, 201), loc(1.05, 1.0, 0.002, 1001)]
    state = SMLMBaGoL.initialize_from_assignments([1, 1, 2], pair;
        sp = SMLMBaGoL.motion_spatial(pair, 0.010, 0.0, 501.0, 1000.0), am = DMAllocation(nothing),
        use_poisson_k_prior = false)
    one = NNDistHist(max_dist = 0.1, n_bins = 10_000)
    SMLMBaGoL.accumulator_update!(one, state, pair, 10.0, 2.0, 1)
    precs = SMLMBaGoL.precompute_loc_precisions(pair, state.spatial)
    (a, _...), (b, _...) = SMLMBaGoL.motion_emitter_params(precs, state.spatial.Λv, [1, 1, 2])
    @test findfirst(>(0), one.counts) == floor(Int, (b[1] - a[1]) / 1e-5) + 1
    @test abs(a[1] - 1.002) > 0.001                     # not the mean of the localizations
end

@testset "an archive of a run with motion does not give other positions" begin
    Random.seed!(6)
    locs = [loc(1 + 0.002randn(), 1 + 0.002randn(), 0.002, k) for k in 1:20:300]
    smld = SMLMData.BasicSMLD(locs, SMLMData.IdealCamera(1:32, 1:32, 0.1), 1001, 1)
    kw = (; n_iterations = 600, burn_in = 300, posterior_pixel_size = 0.0)
    mktempdir() do dir
        run_bagol(smld; motion = :linear, archive_path = joinpath(dir, "motion"), kw...)
        moving = BaGoLArchive(joinpath(dir, "motion"))
        @test_throws r"does not hold the motion model" SMLMBaGoL.compute_from_archive(
            PosteriorImage, moving, 1, locs; pixel_size = 0.001)
        @test_throws r"does not hold the motion model" SMLMBaGoL.compute_from_archive(NNDistHist, moving, 1, locs)
        @test moving.sample_counts[1] > 0
        @test sum(SMLMBaGoL.compute_from_archive(EmitterCountHist, moving, 1, locs)) == moving.sample_counts[1]
        run_bagol(smld; archive_path = joinpath(dir, "still"), kw...)
        still = BaGoLArchive(joinpath(dir, "still"))
        image = SMLMBaGoL.compute_from_archive(PosteriorImage, still, 1, locs; pixel_size = 0.001).image
        @test sum(image) > 0.99 * still.sample_counts[1] > 0
    end
end
