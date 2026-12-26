using Test
using SMLMBaGoL
using SMLMData
using Random
const S = SMLMBaGoL

# A partition image makes the deposit of an emitter that keeps its localizations once, times the
# number of iterations. Its sums are formed in another order than one deposit per iteration, so
# the pixels agree to rounding, here to 1e-12 of the largest.
@testset "an unchanged emitter is deposited once, with its number of iterations" begin
    rng = Xoshiro(2)
    locs = [SMLMData.Emitter2DFit{Float64}(1 + 0.04 * (i % 5) + 0.01randn(rng), 1 + 0.01randn(rng), 1000.0, 0.0,
                0.01, 0.007 + 0.006rand(rng), 0.0, 0.0; σ_xy = 3e-5 * (i % 2), frame = i) for i in 1:40]
    # With motion the deposit is the position at mid-run, which follows from the localizations too.
    moving = S.motion_spatial(locs, 0.010, 0.0, 20.5, 39.0)
    for is_overlap in (nothing, [i % 7 == 0 for i in 1:40]),
            spatial in (S.FlatSpatial(0.0), LocmixSpatial(locs), moving)
        Random.seed!(1)
        state = S.initialize_from_assignments([i % 5 + 1 for i in 1:40], locs; sp = spatial)
        kw = (; pixel_size = 0.002, origin = (0.0, 0.0), is_overlap)
        every, once, missed = PosteriorImage(; kw...), S._TiledPosteriorImage(; kw...), PosteriorImage(; kw...)
        for it in 1:400
            it % 4 == 0 && S.gibbs_allocation_sweep!(state, locs, 8.0, 2.0)
            it % 9 == 0 && S.propose_split_merge!(state, locs, 8.0, 2.0, 60.0)
            it % 3 == 0 && S.propose_birth_death!(state, locs, 8.0, 2.0, 60.0)
            for acc in (every, once, missed)
                acc === missed && it == 200 && continue          # planted error: one iteration left out
                S.accumulator_update!(acc, state, locs, 8.0, 2.0, it)
            end
        end
        waiting = sum(d.iterations for d in once.waiting)
        @test waiting > state.n_active                           # some have stood for several iterations
        a, b, c = (S.accumulator_result(x).image for x in (every, once, missed))
        @test maximum(abs.(a .- b)) < 1e-12 * maximum(a)
        @test maximum(abs.(a .- c)) > 1e-4 * maximum(a)
        @test S.accumulator_result(once).image == b              # reading again adds nothing
        full(acc) = (f = PosteriorImage(; pixel_size = 0.002, xlim = (0.0, 2.0), ylim = (0.0, 2.0)); S.accumulator_merge!(f, acc); f.image)
        @test maximum(abs.(full(every) .- full(once))) < 1e-12 * maximum(a)
    end
end
