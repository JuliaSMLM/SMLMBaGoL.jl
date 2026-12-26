using Test
using SMLMBaGoL
using SMLMData
using SMLMSim
using Random
using Logging

# A fit that measured nothing carries an infinite σ. Such rows are left out with one warning, and
# the run gives what it gives without them; what belongs to a row of the input stays with it.

const F2 = SMLMData.Emitter2DFit{Float64}

"""Molecules 0.2 μm apart, 10 localizations each, σ = 10 nm, `track_id` naming the molecule."""
function clean_field(seed; photons = 1000.0)
    Random.seed!(seed)
    truth = [F2(1 + 0.2i, 1 + 0.2j, photons, 0.0, 0.0, 0.0, 0.0, 0.0; frame = f, track_id = 3(i - 1) + j)
             for i in 1:3 for j in 1:3 for f in 1:10]
    smld = SMLMData.BasicSMLD(truth, SMLMData.IdealCamera(1:64, 1:64, 0.1), 10, 1)
    return SMLMSim.apply_noise(smld, 0.01 * sqrt(photons))
end

failed(; x = 1.3, σx = Inf, σy = Inf, id = 1) = F2(x, 1.3, 0.0, 0.0, σx, σy, 0.0, 0.0; frame = 1, track_id = id)

"""`smld` with `extra` put in after row 4 and at the end, and the rows of the input it keeps."""
function with_failed(smld, extra)
    em = vcat(smld.emitters[1:4], extra[1:1], smld.emitters[5:end], extra[2:end])
    keep = findall(e -> isfinite(e.σ_x) && isfinite(e.σ_y), em)
    return SMLMData.BasicSMLD(em, smld.camera, smld.n_frames, 1), keep
end

"""Run with a fixed seed; the result, the diagnostics and the warnings."""
function heard(f)
    logger = TestLogger(min_level = Logging.Warn)
    Random.seed!(7)
    out = with_logger(f, logger)
    return out, [l.message for l in logger.logs]
end

const FKW = (; n_iterations = 400, burn_in = 200, verbose = false, posterior_pixel_size = 0.0)
places(smld) = [(e.x, e.y, e.σ_x, e.σ_y, e.photons) for e in smld.emitters]

@testset "failed fits change nothing but the row numbers" begin
    clean = clean_field(1)
    (r0, d0), _ = heard(() -> run_bagol(clean; FKW...))
    for bad in ([failed()], [failed(σy = 0.01)], [failed(σx = 0.01)], [failed(x = NaN), failed()])
        dirty, keep = with_failed(clean, bad)
        (r, d), said = heard(() -> run_bagol(dirty; FKW...))
        @test places(r) == places(r0)
        @test count(m -> occursin("$(length(bad)) of $(90 + length(bad)) localizations left out", m), said) == 1
        @test !any(m -> occursin("more than a tenth", m), said)
        @test length(d.partition_ids) == 90 + length(bad)
        @test d.partition_ids[keep] == d0.partition_ids
        @test all(==(0), d.partition_ids[setdiff(eachindex(d.partition_ids), keep)])
    end
    # More than a tenth: the same warning says so; exactly a tenth does not
    for (n, many) in ((10, false), (11, true))
        dirty, _ = with_failed(clean, [failed() for _ in 1:n])
        _, said = heard(() -> run_bagol(dirty; FKW...))
        @test any(m -> occursin("left out", m) && occursin("more than a tenth", m) == many, said)
    end
end

@testset "an error given per localization stays with its row" begin
    clean = clean_field(2)
    τ = collect(range(0.001, 0.009, length = 90))
    dirty, keep = with_failed(clean, [failed(), failed()])
    all_τ = fill(0.5, 92); all_τ[keep] = τ
    (r0, d0), _ = heard(() -> run_bagol(clean; se_adjust = τ, FKW...))
    for se in (all_τ, (all_τ, all_τ))
        (r, d), _ = heard(() -> run_bagol(dirty; se_adjust = se, FKW...))
        @test places(r) == places(r0)
        @test d.se_adjust == d0.se_adjust
    end
    @test_throws r"length 90 != n_locs 92" heard(() -> run_bagol(dirty; se_adjust = τ, FKW...))
end

@testset "the search for the extra error leaves them out too, with one warning" begin
    clean = clean_field(3)
    dirty, _ = with_failed(clean, [failed()])
    kw = (; n_iterations = 300, burn_in = 150, max_steps = 3, n_boot = 0)
    f0, _ = heard(() -> estimate_se_adjust(clean; kw...))
    f, said = heard(() -> estimate_se_adjust(dirty; kw...))
    @test f.tau_hat_um == f0.tau_hat_um
    @test count(m -> occursin("estimate_se_adjust: 1 of 91 localizations left out", m), said) == 1
    (r0, _), _ = heard(() -> run_bagol(clean; se_adjust = :auto, FKW...))
    (r, _), said = heard(() -> run_bagol(dirty; se_adjust = :auto, FKW...))
    @test places(r) == places(r0)
    @test count(m -> occursin("left out", m), said) == 1
end

@testset "nothing but failed fits, and the direct chain" begin
    none = SMLMData.BasicSMLD([failed() for _ in 1:5], SMLMData.IdealCamera(1:64, 1:64, 0.1), 10, 1)
    for se in (0.0, :auto)
        (r, d), said = heard(() -> run_bagol(none; se_adjust = se, FKW...))
        @test isempty(r.emitters) && d.n_emitters == 0
        @test any(m -> occursin("5 of 5 localizations left out", m), said)
    end
    # Its result is by row, so it takes no row away
    @test_throws r"1 of 5 localizations are not valid fits; the first is index 5" run_collapsed_chain(
        vcat(clean_field(4).emitters[1:4], failed()); n_iterations = 20, burn_in = 5)
end

@testset "a comparison with the truth does not count them" begin
    clean = clean_field(5)
    dirty, _ = with_failed(clean, [failed(id = 9), failed(id = 9)])
    truth = [(1 + 0.2i, 1 + 0.2j) for i in 1:3 for j in 1:3]
    (r0, d0), _ = heard(() -> run_bagol(clean; FKW...))
    (r, d), _ = heard(() -> run_bagol(dirty; FKW...))
    a = compute_report(r0, d0; true_positions = truth, locs_smld = clean)
    b = compute_report(r, d; true_positions = truth, locs_smld = dirty)
    for name in (:n_locs, :empirical_counts, :rmse_oracle, :true_partition_k, :rmse, :jaccard)
        @test isequal(getfield(a, name), getfield(b, name))
    end
    @test isfinite(b.rmse_oracle) && sum(b.true_partition_k) == 9
end

@testset "field of view and partitions" begin
    clean = clean_field(6)
    dirty, _ = with_failed(clean, [failed(x = 9.0)])
    @test compute_fov(dirty) == compute_fov(clean)
    # One infinite σ joined all localizations into one partition without a word
    @test length(partition_locs(clean.emitters)[1]) == 9
    @test_throws r"partition_locs: 1 of 91 localizations are not valid fits; the first is index 5" partition_locs(dirty.emitters)
end
