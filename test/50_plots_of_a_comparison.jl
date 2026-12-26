using Test
using SMLMBaGoL
using SMLMData
using Random

# What the plots of a comparison with a known truth draw: the error of each matched emitter beside
# its own uncertainty, and the emitters found in each partition beside the molecules it holds.

const E2 = SMLMData.Emitter2DFit{Float64}
emitter(x, y, σx, σy = σx) = E2(x, y, 5.0, 0.0, σx, σy, 0.0, 0.0)

@testset "each error is drawn with the emitter it belongs to" begin
    truth = [(1.0, 1.0), (2.0, 1.0)]
    # The first emitter matches nothing; the second is 2 nm off at 1 nm, the third 5 nm at 3 and 4
    found = [emitter(1.1, 1.0, 0.010), emitter(1.002, 1.0, 0.001), emitter(2.003, 1.004, 0.003, 0.004)]
    m = match_positions(found, truth)
    c = SMLMBaGoL._compute_calibration(found, truth, m.assignments)
    @test c.expected_error ≈ [sqrt(2) * 0.001, 0.005]
    @test c.actual_error ≈ [0.002, 0.005]
    @test c.mahal_d2 ≈ [4.0, 2.0]
    none = SMLMBaGoL._compute_calibration(found[1:1], truth, [0])
    @test isempty(none.expected_error) && isempty(none.actual_error)
end

@testset "partitions are compared with the molecules they hold" begin
    # Structures of one and of three molecules, 1 um apart
    Random.seed!(4)
    sites = [(1.0, 1.0), (2.0, 1.0), (2.04, 1.0), (2.02, 1.035)]
    sim = simulate_localizations(sites; mean_count = 30.0, count_model = :fixed, fixed_sigma = 0.004)
    result, d = run_bagol(sim.smld; n_iterations = 1000, burn_in = 500, posterior_pixel_size = 0.0)
    r = compute_report(result, d; true_positions = sites, locs_smld = sim.smld)
    @test sort(d.partition_k) == [1, 3]
    @test r.true_partition_k == d.partition_k
    # Unknown without the localizations, or when they do not say their molecule
    @test isempty(compute_report(result, d; true_positions = sites).true_partition_k)
    for e in sim.smld.emitters
        e.track_id = 0
    end
    @test isempty(compute_report(result, d; true_positions = sites, locs_smld = sim.smld).true_partition_k)
end
