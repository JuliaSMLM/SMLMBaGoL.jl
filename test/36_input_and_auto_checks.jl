using Test
using SMLMBaGoL
using SMLMData
using SMLMSim
using Random

# Checks that stop a run whose answer would be wrong, each through the public entry points.

# Molecules at `sites` (μm), `n` localizations each at reported and true σ, from SMLMSim.
function checks_field(sites, n; σ = 0.01, photons = 1000.0)
    em = [SMLMData.Emitter2DFit{Float64}(x, y, photons, 0.0, 0.0, 0.0, 0.0, 0.0;
              frame = b, track_id = i) for (i, (x, y)) in enumerate(sites) for b in 1:n]
    truth = SMLMData.BasicSMLD(em, SMLMData.IdealCamera(1:64, 1:64, 0.1), n, 1)
    return SMLMSim.apply_noise(truth, σ * sqrt(photons))
end

@testset "impossible fits are refused at entry" begin
    Random.seed!(1)
    smld = checks_field([(1 + 0.2i, 1 + 0.2j) for i in 1:3 for j in 1:3], 10)
    with(l) = SMLMData.BasicSMLD(vcat(smld.emitters[1:4], l, smld.emitters[5:end]),
                                 smld.camera, smld.n_frames, 1)
    fit(; x = 1.3, σx = 0.01, σy = 0.01, σxy = 0.0) =
        SMLMData.Emitter2DFit{Float64}(x, 1.3, 1000.0, 0.0, σx, σy, 0.0, 0.0; σ_xy = σxy)
    kw = (; n_iterations = 50, burn_in = 10, verbose = false, posterior_pixel_size = 0.0)
    for bad in (fit(σx = NaN), fit(σy = NaN), fit(σx = 0.0), fit(σy = -0.01), fit(x = NaN),
                fit(x = Inf), fit(σxy = 2e-4)), model in (:locmix, :ipp)
        @test_throws r"1 of 91 localizations are not valid fits; the first is index 5" run_bagol(
            with(bad); spatial_model = model, kw...)
    end
    nan = with(fit(σx = NaN))
    @test_throws ArgumentError run_collapsed_chain(nan.emitters; n_iterations = 20, burn_in = 5)
    @test_throws ArgumentError estimate_se_adjust(nan)
    @test run_bagol(smld; kw...)[1] isa SMLMData.BasicSMLD
    # σ = 0 is a valid input when se_adjust supplies the whole error; a negative σ never is.
    bare(σ) = SMLMData.BasicSMLD([SMLMData.Emitter2DFit{Float64}(e.x, e.y, e.photons, e.bg,
        σ, σ, 0.0, 0.0; frame = e.frame) for e in smld.emitters], smld.camera, smld.n_frames, 1)
    @test length(run_bagol(bare(0.0); se_adjust = 0.01, kw...)[1].emitters) ≥ 9
    @test_throws r"90 of 90 localizations are not valid fits" run_bagol(bare(0.0); kw...)
    @test_throws r"90 of 90 localizations are not valid fits" run_bagol(bare(-0.01);
        se_adjust = 0.01, kw...)
end

@testset "a density that is not in the model is not reported" begin
    Random.seed!(2)
    smld = checks_field([(1 + 0.2i, 1.0) for i in 1:4], 10)
    kw = (; n_iterations = 200, burn_in = 100, verbose = false, posterior_pixel_size = 0.0)
    dl = run_bagol(smld; spatial_model = :locmix, kw...)[2]
    @test isnan(dl.final_ρ) && all(isnan, dl.convergence_trace.rho)
    di = run_bagol(smld; spatial_model = :ipp, kw...)[2]
    @test isfinite(di.final_ρ) && all(isfinite, di.convergence_trace.rho)
end

@testset "automatic se_adjust stops when its start was not above the root" begin
    # Hexamers 25 nm wide with correct σ: grouped at the 8 nm start each hexamer is one
    # blob, whose width reads as extra error above 8 nm. The estimate used to be applied and
    # every hexamer came back as one emitter.
    Random.seed!(1)
    hexamer = SMLMSim.Nmer2D(; n = 6, d = 0.025)
    sites = [(1 + 0.4i + hexamer.x[m], 1 + 0.4j + hexamer.y[m])
             for i in 1:4 for j in 1:4 for m in 1:6]
    smld = checks_field(sites, 15; σ = 0.005)
    @test_logs (:warn, r"not over-merged") match_mode = :any begin
        @test_throws r"se_adjust=:auto refused its own estimate" run_bagol(smld;
            se_adjust = :auto, n_iterations = 300, burn_in = 150, verbose = false,
            posterior_pixel_size = 0.0)
    end
end

@testset "3D localizations need a prior that covers z" begin
    Random.seed!(11)
    em = [SMLMData.Emitter3DFit{Float64}(1.0, 1.0, 0.4, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
              frame = b, track_id = 1) for b in 1:12]
    truth = SMLMData.BasicSMLD(em, SMLMData.IdealCamera(1:16, 1:16, 0.1), 12, 1)
    locs = SMLMSim.apply_noise(truth, sqrt(1000.0) .* [0.01, 0.01, 0.02]).emitters
    kw = (; n_iterations = 100, burn_in = 20)
    @test_throws r"over x and y only.*:flat or :ipp" run_collapsed_chain(locs; kw...)
    @test_throws ArgumentError run_collapsed_chain(locs; spatial_model = :locmix, kw...)
    for model in (:flat, :ipp)
        @test run_collapsed_chain(locs; spatial_model = model, kw...) isa CollapsedChainResult
    end
end

@testset "the :ipp density prior does not depend on the length unit" begin
    # The same localizations written in a unit 16 times smaller are the same data. The prior
    # on the emitter density used to be fixed at 1 μm², which held a dense field of 0.25 μm²
    # to about 90% of its emitters and did nothing at 16 times the scale.
    Random.seed!(3)
    x, y, _ = SMLMSim.uniform2D(250.0, SMLMSim.Nmer2D(; n = 1, d = 0.0), 0.5, 0.5)
    smld = checks_field(collect(zip(1 .+ x, 1 .+ y)), 10)
    scaled(k) = SMLMData.BasicSMLD([SMLMData.Emitter2DFit{Float64}(k * e.x, k * e.y,
        e.photons, e.bg, k * e.σ_x, k * e.σ_y, 0.0, 0.0; frame = e.frame,
        track_id = e.track_id) for e in smld.emitters], smld.camera, smld.n_frames, 1)
    function mean_count(k)
        Random.seed!(5)
        _, dg = run_bagol(scaled(k); spatial_model = :ipp, intensity_bandwidth = 0.2k,
            verbose = false, posterior_pixel_size = 0.0)
        sum((0:length(dg.posterior_k) - 1) .* dg.posterior_k) / sum(dg.posterior_k)
    end
    @test isapprox(mean_count(1.0), mean_count(16.0); rtol = 0.03)
    # One emitter alone, whose localizations span a field of a few σ, stays one emitter.
    n = map(1:10) do s
        Random.seed!(s)
        r, _ = run_bagol(checks_field([(1.0, 1.0)], 10); spatial_model = :ipp,
                         verbose = false, posterior_pixel_size = 0.0)
        length(r.emitters)
    end
    @test sum(n) ≤ 12
end
