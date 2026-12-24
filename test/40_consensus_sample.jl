using Test
using SMLMBaGoL
using SMLMData
using Random
const S = SMLMBaGoL

@testset "the sample closest to the similarity matrix, by pairs within clusters" begin
    # The definition, over all pairs, first of equals
    plain(samples, psm) = argmin([S._association_psm_distance(z, psm) for z in samples])
    # The sum over pairs within clusters alone, without the full distance for near ties
    within(z, psm) = sum(z[i] == z[j] ? 1 - 2psm[i, j] : 0.0 for j in eachindex(z) for i in 1:j-1)
    ties = 0
    for seed in 1:500
        rng = Xoshiro(seed); n = rand(rng, 5:30); T = rand(rng, 6:40)
        base = rand(rng, Int16(1):Int16(4), n)
        # samples near one grouping, under changing labels, so that equal and tied ones occur
        samples = map(1:T) do _
            z = copy(base); z[rand(rng, 1:n)] = rand(rng, 1:5)
            Int16.(randperm(rng, 7))[z]
        end
        psm = [sum(z[i] == z[j] for z in samples) / T for i in 1:n, j in 1:n]
        @test S._closest_to_psm(samples, psm) == plain(samples, psm)
        ties += argmin([within(z, psm) for z in samples]) != plain(samples, psm)
    end
    @test ties > 0           # rounding alone would have chosen another sample at times
end

@testset "statistics by label in one pass" begin
    rng = Xoshiro(3)
    locs = [SMLMData.Emitter2DFit{Float64}(rand(rng), rand(rng), 1000.0, 0.0, 0.01, 0.02, 0.0, 0.0; σ_xy = 5e-5) for _ in 1:60]
    z = rand(rng, Int16[2, 3, 7, 11], 60); labels = sort(unique(z))
    @test all(zip(S._stats_by_label(z, labels, locs), labels)) do (cs, lab)
        plain = foldl(S.add_loc, locs[z .== lab]; init = ClusterStats())
        cs.n == plain.n && cs.Λ ≈ plain.Λ && cs.η ≈ plain.η && cs.quad ≈ plain.quad && cs.log_det_sum ≈ plain.log_det_sum
    end
end
