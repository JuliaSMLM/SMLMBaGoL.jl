using Test
using SMLMBaGoL
using SMLMData
using Random
using Statistics
import SMLMSim

# A large cluster is cut into pieces that hold copies of each other's localizations near the cut.
# The lists of the pieces are joined into one: an emitter on a cut is returned once, from each of
# its localizations once, and two emitters on either side of a cut stay two.

const B = SMLMBaGoL
const E2 = SMLMData.Emitter2DFit{Float64}

"""A dense region simulated by SMLMSim: emitters at random places, `density` to a square um."""
function dense_region(seed; density = 300.0, width = 1.0)
    Random.seed!(seed)
    cam = SMLMData.IdealCamera(1:32, 1:32, 0.1)
    params = SMLMSim.StaticSMLMConfig(; density = density, nframes = 1000, framerate = 50.0,
        ndatasets = 1, σ_psf = 0.13, minphotons = 50)
    x, y, _ = SMLMSim.uniform2D(density, SMLMSim.Nmer2D(; n = 1, d = 0.0), width, width)
    start = [E2(1 + x[i], 1 + y[i], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0; track_id = i) for i in eachindex(x)]
    smld, _ = SMLMSim.simulate(params; starting_conditions = start, camera = cam,
        molecule = SMLMSim.GenericFluor(photons = 1e4, k_off = 50.0, k_on = 0.5))
    return smld
end

loc(x, y, σx, σy = σx; σxy = 0.0) =
    E2(x, y, 1000.0, 0.0, σx, σy, 0.0, 0.0; σ_xy = σxy)

"""Two pieces of one cluster: `core1`, `core2` index `locs`, the rest of each piece are copies."""
function two_pieces(locs, piece1, core1, piece2, core2)
    piece(k, held, core) = Partition{E2}(k, locs[held], held, trues(length(held)), 9,
                                         BitVector(!in(i, core) for i in held))
    return [piece(1, piece1, core1), piece(2, piece2, core2)]
end

"""The estimates of piece `k` when its localizations are in these groups (whole-input indices)."""
function estimates(locs, pieces, k, groups; margin = 0.03)
    labels = zeros(Int, length(pieces[k].locs))
    for (g, members) in enumerate(groups), i in members
        labels[findfirst(==(i), pieces[k].original_indices)] = g
    end
    found = [B.emitter_from_members(locs, members, g) for (g, members) in enumerate(groups)]
    home = zeros(Int, length(locs))
    for (q, p) in enumerate(pieces), (j, i) in enumerate(p.original_indices)
        p.is_overlap[j] || (home[i] = q)
    end
    return B.partition_estimates(found, labels, pieces[k], k, margin, home)
end

"""The emitters of the whole field, as `run_bagol` makes them."""
joined(locs, est, pieces; margin = 0.03) =
    [isempty(members) ? est[i].emitter : B.emitter_from_members(locs, members, 1)
     for (i, members) in B.combine_partitions(est, pieces, margin)]

@testset "localizations near a cut are flagged" begin
    locs = dense_region(1).emitters
    margin = 0.03
    pieces = filter(p -> p.parent_id > 0, partition_locs(locs; max_size = 250, boundary_margin = margin)[1])
    @test length(pieces) > 5
    home = zeros(Int, length(locs))
    flagged = falses(length(locs))
    for p in pieces, (j, i) in enumerate(p.original_indices)
        p.is_overlap[j] || (home[i] = p.id)
    end
    for p in pieces, (j, i) in enumerate(p.original_indices)
        p.is_boundary[j] && (flagged[i] = true)
    end
    dist(i, j) = hypot(locs[i].x - locs[j].x, locs[i].y - locs[j].y)
    cut = findall(>(0), home)
    beside = [i for i in cut if any(j -> home[j] != home[i] && dist(i, j) < margin, cut)]
    @test length(beside) > 200
    @test all(flagged[beside])
    # nothing else but the outline of the uncut cluster, and every copy says the same as the core
    x, y = extrema(locs[i].x for i in cut), extrema(locs[i].y for i in cut)
    inside(i) = min(locs[i].x - x[1], x[2] - locs[i].x, locs[i].y - y[1], y[2] - locs[i].y) > margin
    @test !any(flagged[filter(inside, setdiff(cut, beside))])
    @test all(p.is_boundary == flagged[p.original_indices] for p in pieces)
end

@testset "an emitter found on both sides rests on each localization once" begin
    # Ten localizations of one emitter, unequal and correlated uncertainties. Each piece holds
    # nine of them; both have grouped what they hold.
    Random.seed!(2)
    locs = map(1:10) do i
        σx, σy = 0.006 + 0.004rand(), 0.006 + 0.004rand()
        loc(1 + (i <= 5 ? -0.006 : 0.006) + 0.002randn(), 1 + 0.004randn(), σx, σy; σxy = 0.4σx * σy)
    end
    pieces = two_pieces(locs, collect(1:9), 1:5, collect(2:10), 6:10)
    est = [estimates(locs, pieces, 1, [1:9]); estimates(locs, pieces, 2, [2:10])]
    est = [B.PartitionEstimate(e.emitter, e.members, e.partition, true, true) for e in est]  # both report it
    e = only(joined(locs, est, pieces))
    union_of_both = B.make_emitter(B.build_cluster_stats(locs, 1:10), 1)
    @test e.photons == 10
    for f in (:x, :y, :σ_x, :σ_y, :σ_xy)
        @test getfield(e, f) ≈ getfield(union_of_both, f) rtol = 1e-10
    end
end

@testset "without copies the two halves count by their precision" begin
    # Half the emitter on each side of the cut, one side known half as well: it weighs 1/5, at
    # any scale of σ
    for σ in (0.0005, 0.002, 0.005, 0.05)
        locs = [loc(1.0, 1.0, σ), loc(1.0 + 3σ, 1.0, 2σ)]
        pieces = two_pieces(locs, [1], [1], [2], [2])
        est = [estimates(locs, pieces, 1, [[1]]; margin = 4σ); estimates(locs, pieces, 2, [[2]]; margin = 4σ)]
        e = only(joined(locs, est, pieces; margin = 4σ))
        @test (e.x - 1.0) / 3σ ≈ 0.2 rtol = 1e-6
        @test e.σ_x ≈ σ / sqrt(1.25) rtol = 1e-6
        @test e.photons == 2
    end
end

@testset "wide uncertainties do not keep an emitter from being merged" begin
    # Three localizations on each side, two of them in common, with uncertainties above the median:
    # the estimates are 33 nm apart, more than the 30 nm margin, and well inside their gate.
    locs = [loc(1.0 + x, 1.0, 0.02) for x in (0.0, 0.02, 0.06, 0.1)]
    pieces = two_pieces(locs, [1, 2, 3], [1, 2], [2, 3, 4], [3, 4])
    est = [estimates(locs, pieces, 1, [1:3]); estimates(locs, pieces, 2, [2:4])]
    @test est[2].emitter.x - est[1].emitter.x > 0.03
    @test only(joined(locs, est, pieces)).photons == 4
end

@testset "uncut partitions: the gate does not reach far along a sharp axis" begin
    # Two localizations 60 nm apart in x, known to 3 nm in x and 30 nm in y
    locs = [loc(1.0, 1.0, 0.003, 0.03), loc(1.06, 1.0, 0.003, 0.03)]
    pieces = [Partition{E2}(k, locs[[k]], [k], trues(1), 0) for k in 1:2]
    est = [estimates(locs, pieces, 1, [[1]]); estimates(locs, pieces, 2, [[2]])]
    @test B._gate_distance(est[1].emitter, est[2].emitter) < 1
    @test length(joined(locs, est, pieces)) == 2
end

@testset "two emitters on either side of a cut stay two" begin
    # 5 nm apart with 4 localizations of 8 nm each: closer than the 2σ gate, but both pieces hold
    # all eight and both have made two groups of them.
    locs = [[loc(1.0 + 0.001i, 1.0, 0.008) for i in 1:4]; [loc(1.005 + 0.001i, 1.0, 0.008) for i in 1:4]]
    pieces = two_pieces(locs, collect(1:8), 1:4, collect(1:8), 5:8)
    est = [estimates(locs, pieces, 1, [1:4, 5:8]); estimates(locs, pieces, 2, [1:4, 5:8])]
    @test B._gate_distance(est[1].emitter, est[4].emitter) < 1
    @test [e.is_core for e in est] == [true, false, false, true]
    e = joined(locs, est, pieces)
    @test length(e) == 2
    @test [q.photons for q in e] == [4, 4]
    @test e[1] === est[1].emitter && e[2] === est[4].emitter       # and are left as they were
end

@testset "a piece does not report an emitter of its neighbor's localizations" begin
    # Twenty localizations of one emitter, core in piece 1. Piece 2 holds copies of three of them
    # and has put them into a small emitter with one of its own, which lies nearest to their mean.
    Random.seed!(5)
    locs = [[loc(1 + 0.005randn(), 1 + 0.005randn(), 0.005) for _ in 1:20]; loc(1.0, 1.0, 0.005)]
    near = partialsortperm([hypot(l.x - 1, l.y - 1) for l in locs[1:20]], 18:20)
    pieces = two_pieces(locs, collect(1:20), 1:20, [near; 21], [21])
    est = [estimates(locs, pieces, 1, [1:20]); estimates(locs, pieces, 2, [[near; 21]])]
    @test [e.is_core for e in est] == [true, false]
    @test only(joined(locs, est, pieces)).photons == 20
    @test B.emitter_home([1, 2, 3], [4, 4, 2]) == 4
    @test B.emitter_home([1, 2, 3, 4], [3, 2, 3, 2]) == 2          # a tie: the lower number
end

@testset "pieces that share nothing at an emitter are joined by distance" begin
    # Both pieces hold a copy, but none of this emitter's localizations
    locs = [loc(1.0, 1.0, 0.004), loc(1.003, 1.0, 0.004), loc(1.5, 1.0, 0.004), loc(1.6, 1.0, 0.004)]
    pieces = two_pieces(locs, [1, 3, 4], [1, 3], [2, 3, 4], [2, 4])
    est = [estimates(locs, pieces, 1, [[1], [3], [4]]); estimates(locs, pieces, 2, [[2], [3], [4]])]
    @test sort([e.photons for e in joined(locs, est, pieces)]) == [1, 1, 2]
end

@testset "an emitter that each piece leaves to the other is returned" begin
    # Piece 1 sees localizations 1:9, piece 2 sees 2:10, and each one's mean lies nearest to a
    # localization that is core in the other.
    x = [1.002, 1.002, 1.002, 1.002, 1.0045, 0.9955, 0.998, 0.998, 0.998, 0.998]
    locs = [loc(v, 1.0, 0.008) for v in x]
    pieces = two_pieces(locs, collect(1:9), 1:5, collect(2:10), 6:10)
    est = [estimates(locs, pieces, 1, [1:9]); estimates(locs, pieces, 2, [2:10])]
    est = [B.PartitionEstimate(e.emitter, e.members, e.partition, false, true) for e in est]
    e = only(joined(locs, est, pieces))
    @test e.photons == 10
    @test e.x ≈ mean(x) rtol = 1e-10
    # not when most of its localizations are in emitters that are reported
    parts = [B.PartitionEstimate(B.emitter_from_members(locs, m, k), m, 2, true, true) for (k, m) in enumerate((2:4, 6:9))]
    @test [q.photons for q in joined(locs, [est; parts], pieces)] == [3, 4]
end

@testset "three pieces that meet" begin
    locs = [loc(1.0 + 0.001i, 1.0 + 0.001 * (i % 3), 0.008) for i in 1:9]
    held = collect(1:9)
    pieces = [Partition{E2}(k, locs, held, trues(9), 9, BitVector(cld(i, 3) != k for i in held)) for k in 1:3]
    est = [B.PartitionEstimate(B.emitter_from_members(locs, 1:9, 1), held, k, true, true) for k in 1:3]
    e = only(joined(locs, est, pieces))
    @test e.photons == 9
    @test e.x ≈ mean(l.x for l in locs) rtol = 1e-10
end

@testset "run_bagol on a cut region" begin
    smld = dense_region(3)
    n = length(smld.emitters)
    for (motion, model) in ((:none, :ipp), (:none, :locmix), (:linear, :locmix))
        Random.seed!(1)
        r, d = run_bagol(smld; max_partition_size = 250, n_iterations = 600, burn_in = 300, motion,
                         spatial_model = model, posterior_pixel_size = 0.004, verbose = false)
        @test d.n_partitions > 5
        @test length(r.emitters) == d.n_emitters == sum(d.partition_k)
        # nearly every localization is in one emitter, once
        @test 0.95n < sum(e.photons for e in r.emitters) < 1.05n
        # The count per iteration and the image weigh a cluster by its share of core localizations:
        # both agree with the list
        if motion === :none
            @test mean(d.count_trace) ≈ length(r.emitters) rtol = 0.1
            @test sum(d.posterior_image.image) / 300 ≈ mean(d.count_trace) rtol = 0.02
        else
            @test size(d.motion.velocities, 1) == d.n_emitters
            @test d.motion.n == [e.photons for e in r.emitters]
        end
    end
end
