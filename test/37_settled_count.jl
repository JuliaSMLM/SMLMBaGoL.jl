using Test
using SMLMBaGoL
using SMLMData
using SMLMSim
using Random

# Does the emitter count settle within a default run, and can a user tell?

@testset "wrong splits are undone within a default run" begin
    # Single emitters with 50 localizations each, close enough that partitions hold about 20
    # of them. When a merge picked its pair of clusters at random among all pairs, a wrongly
    # split emitter was offered its merge about once in 200 merge attempts,
    # single-localization moves cannot dissolve half of 50, and the average count came out
    # about 6% high.
    Random.seed!(2)
    x, y, _ = SMLMSim.uniform2D(80.0, SMLMSim.Nmer2D(; n = 1, d = 0.0), 0.7, 0.7)
    em = [SMLMData.Emitter2DFit{Float64}(1 + x[i], 1 + y[i], 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0;
              frame = b, track_id = i) for i in eachindex(x) for b in 1:50]
    truth = SMLMData.BasicSMLD(em, SMLMData.IdealCamera(1:32, 1:32, 0.1), 50, 1)
    smld = SMLMSim.apply_noise(truth, 0.01 * sqrt(1000.0))
    runs = map(1:2) do s
        Random.seed!(s)
        run_bagol(smld; spatial_model = :ipp, verbose = false, posterior_pixel_size = 0.0)[2]
    end
    for d in runs
        @test sum(d.count_trace) / length(d.count_trace) ≤ 1.02 * length(x)
    end

    @testset "count trace and count_rhat" begin
        d = runs[1]
        @test length(d.count_trace) == 2000
        k = round.(Int, d.count_trace)
        @test [count(==(j - 1), k) for j in eachindex(d.posterior_k)] == d.posterior_k
        @test count_rhat(d).rhat ≥ sqrt((1000 - 1) / 1000)
        @test count_rhat(d).difference == 0
        c = count_rhat(runs...)
        @test c.rhat == split_gelman_rubin([r.count_trace for r in runs])
        @test c.means == [sum(r.count_trace) / 2000 for r in runs]
        @test c.difference ≈ abs(c.means[1] - c.means[2]) / (sum(c.means) / 2)
    end
end

@testset "split/merge on neighbors samples the exact law on its own" begin
    # Two clumps 2.5σ apart, 5 localizations: 52 groupings. The move alone, no other moves.
    S = SMLMBaGoL
    xy = [(1.0, 1.0), (1.008, 0.995), (0.996, 1.006), (1.025, 1.0), (1.031, 1.004)]
    locs = [SMLMData.Emitter2DFit{Float64}(x, y, 1000.0, 0.0, 0.01, 0.01, 0.0, 0.0; frame = i)
            for (i, (x, y)) in enumerate(xy)]
    parts = enumerate_canonical_partitions(5, 5)
    index = Dict(Tuple(z) => i for (i, z) in enumerate(parts))
    la = log(S.area(S.UniformSpatialPrior(locs)))
    for (target, sp, ρ, mult) in ((DMFlatTarget(), FlatSpatial(la), 300.0, :factorial),
                                  (DMLocmixTarget(), LocmixSpatial(locs), 2.0, :none))
        p, _ = exact_posterior(parts, locs, target; μ = 3.0, shape = 2.0, ρ,
                               label_multiplicity = mult)
        Random.seed!(6)
        state = S.initialize_from_assignments(ones(Int, 5), locs; sp, am = DMAllocation(nothing))
        counts = zeros(Int, length(parts))
        for it in 1:400_000
            S.propose_split_merge!(state, locs, 3.0, 2.0, ρ)
            counts[index[Tuple(canonicalize(state.assignments))]] += 1
        end
        @test sum(abs.(counts ./ sum(counts) .- p)) / 2 < 0.01
        # the statistics kept with the state are those of its grouping
        fresh = S.initialize_from_assignments(state.assignments, locs; sp,
                                              am = DMAllocation(nothing))
        @test state.n_active == fresh.n_active
        @test S._total_spatial_lml(state) ≈ S._total_spatial_lml(fresh)
    end
    # the return type is inferred for every spatial and allocation model
    imap = S.build_intensity_map(locs, S.UniformSpatialPrior(locs); bandwidth = 0.2)
    for sp in (FlatSpatial(la), LocmixSpatial(locs), IntensitySpatial(imap, 5)),
        am in (DMAllocation(nothing), DecoupledAllocation(), CategoricalAllocation())
        state = S.initialize_from_assignments([1, 1, 1, 2, 2], locs; sp, am)
        @test (@inferred S.propose_split_merge!(state, locs, 3.0, 2.0, 2.0)) isa
              Tuple{Bool,Symbol}
    end
    # one attempt per ten expected emitters, at least one
    @test S._n_split_merge(50, 50.0) == 1
    @test S._n_split_merge(1000, 10.0) == 10
end

@testset "a spot no wider than one emitter is not cut" begin
    Random.seed!(8)
    spot(x, n, id) = [SMLMData.Emitter2DFit{Float64}(x, 1.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                          frame = b, track_id = id) for b in 1:n]
    field(em) = SMLMSim.apply_noise(SMLMData.BasicSMLD(em,
        SMLMData.IdealCamera(1:32, 1:32, 0.1), 300, 1), 0.01 * sqrt(1000.0))
    one = field(spot(1.0, 300, 1))
    row = field(vcat((spot(1 + 0.04i, 100, i) for i in 1:6)...))
    kw = (; max_size = 100)
    @test length(SMLMBaGoL.partition_locs(one.emitters; kw...)[1]) == 1
    @test length(SMLMBaGoL.partition_locs(row.emitters; kw...)[1]) > 1
    @test isempty(SMLMBaGoL.partition_locs(one.emitters; skip_size = 200, kw...)[1])
    # cut into pieces, this emitter came back as 4 or more
    r, d = run_bagol(one; max_partition_size = 100, spatial_model = :ipp, verbose = false,
                     n_iterations = 1000, burn_in = 500, posterior_pixel_size = 0.0)
    @test d.n_partitions == 1
    @test length(r.emitters) ≤ 2
end

@testset "small pieces of a dense region are named to the user" begin
    # One chain of 12 emitters 4σ apart with 200 localizations each: 2400 localizations. The
    # warning starts at an estimate of 1000 / 6 = 167 localizations per emitter. Here it lies
    # between 210 and 243 in 60 noise draws on Julia 1.10 and on 1.13, clear of that limit.
    Random.seed!(4)
    em = [SMLMData.Emitter2DFit{Float64}(1 + 0.04i, 1.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0;
              frame = b, track_id = i) for i in 1:12 for b in 1:200]
    truth = SMLMData.BasicSMLD(em, SMLMData.IdealCamera(1:32, 1:32, 0.1), 200, 1)
    smld = SMLMSim.apply_noise(truth, 0.01 * sqrt(1000.0))
    pieces = SMLMBaGoL.partition_locs(smld.emitters)[1]
    @test 200 ≤ SMLMBaGoL._locs_per_spot(pieces) ≤ 260
    kw = (; n_iterations = 100, burn_in = 50, verbose = false, posterior_pixel_size = 0.0)
    warning = (:warn, r"pieces of at most 1000 localizations.*max_partition_size = 2000"s)
    @test_logs warning match_mode = :any run_bagol(smld; kw...)
    @test_logs warning match_mode = :any run_bagol(smld; overlap = 0.0, kw...)
    @test_logs min_level = Base.CoreLogging.Warn run_bagol(smld; max_partition_size = 2000, kw...)
end
