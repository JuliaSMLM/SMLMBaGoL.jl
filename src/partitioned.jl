# One list of emitters from the partitions' own lists
#
# A piece cut from a larger cluster also holds copies of its neighbors' localizations near the
# cut, so both pieces may estimate the same emitter, mostly from the same localizations.

"""
    emitter_near_boundary(emitter, partition, margin)

Check if an emitter is near any boundary localization in the partition.
"""
function emitter_near_boundary(
    emitter::SMLMData.Emitter2DFit,
    partition::Partition,
    margin::Float64
)
    for (i, is_bound) in enumerate(partition.is_boundary)
        if is_bound
            loc = partition.locs[i]
            dx = emitter.x - loc.x
            dy = emitter.y - loc.y
            if sqrt(dx^2 + dy^2) < 2 * margin
                return true
            end
        end
    end
    return false
end

"""
    emitter_home(members, home) -> Int

The partition that reports the emitter made from the localizations `members`: the one in which
most of them are core (the lowest number at a tie). `home[i]` is the partition in which
localization `i` is core.
"""
function emitter_home(members, home)
    best = 0; n_best = 0; previous = 0; n = 0
    for p in sort!(home[members])
        n = p == previous ? n + 1 : 1
        previous = p
        n > n_best && ((best, n_best) = (p, n))
    end
    return best
end

"""
    PartitionEstimate

One partition's estimate of an emitter.

# Fields
- `emitter`: The estimate
- `members`: The localizations it was made from, as indices into the whole input
- `partition`: Number of the partition
- `is_core`: Whether that partition reports it ([`emitter_home`](@ref))
- `near_boundary`: Whether it is looked at for the merge ([`emitter_near_boundary`](@ref))
"""
struct PartitionEstimate
    emitter::SMLMData.Emitter2DFit{Float64}
    members::Vector{Int}
    partition::Int
    is_core::Bool
    near_boundary::Bool
end

"""
    partition_estimates(emitters, labels, partition, number, margin, home) -> Vector{PartitionEstimate}

The estimates of partition `number`. `labels` groups its localizations; `emitters` holds one
emitter per label, in the order of the sorted labels. `home[i]` is the partition in which
localization `i` of the whole input is core.
"""
function partition_estimates(emitters, labels, partition::Partition, number::Int, margin::Float64, home)
    index = Dict(label => k for (k, label) in enumerate(sort!(unique(labels))))
    members = [Int[] for _ in emitters]
    for (label, i) in zip(labels, partition.original_indices)
        push!(members[index[label]], i)
    end
    return [PartitionEstimate(e, m, number, emitter_home(m, home) == number,
                              emitter_near_boundary(e, partition, margin))
            for (e, m) in zip(emitters, members)]
end

_position_variance(e) = e.σ_x^2 + e.σ_y^2

# Distance of two estimates in units of the largest one allowed for one emitter, twice the root
# of the summed variances of both along both axes.
_gate_distance(a, b) =
    hypot(a.x - b.x, a.y - b.y) / (2 * sqrt(_position_variance(a) + _position_variance(b)))

"""
    _same_emitter(a, b, held, margin) -> Bool

Whether two estimates from different partitions are of one emitter. `held[p]` is the set of
localizations that partition `p` holds, copies included, when it is a piece with copies of its
neighbors' localizations, and `nothing` otherwise.

They must pass the 2σ gate. Where both partitions hold localizations of either estimate, they must
also have put those into the same group: more than half are in both. If each partition found two
groups there, there are two emitters, however close. Where they hold none in common, the gate alone
decides, up to a distance of `margin` (μm): it takes the sum over both axes, so where the
uncertainties of the axes differ much it passes pairs far apart along the sharp one.
"""
function _same_emitter(a::PartitionEstimate, b::PartitionEstimate, held, margin::Float64)
    _gate_distance(a.emitter, b.emitter) < 1 || return false
    in_a, in_b = held[a.partition], held[b.partition]
    shared = in_a === nothing || in_b === nothing ? 0 :
        count(in(in_b), a.members) + count(in(in_a), b.members)         # those in both counted twice
    if shared == 0
        near = hypot(a.emitter.x - b.emitter.x, a.emitter.y - b.emitter.y) < margin
        return near && a.is_core && b.is_core
    end
    common = length(intersect(a.members, b.members))
    return 2 * common > shared - common
end

"""
    match_across_partitions(estimates, partitions, margin) -> Vector{Vector{Int}}

Groups of estimates (as indices, two or more to a group) that are of one emitter, at most one
from each partition. Every pair of partitions is matched by Hungarian assignment on the distance
in units of the gate; pairs that are not of one emitter ([`_same_emitter`](@ref)) cost as much as
no pair at all.
"""
function match_across_partitions(estimates::Vector{PartitionEstimate}, partitions, margin::Float64)
    near = findall(e -> e.near_boundary, estimates)
    length(near) < 2 && return Vector{Int}[]
    held = [any(p.is_overlap) ? Set(p.original_indices) : nothing for p in partitions]
    coords = stack([estimates[i].emitter.x, estimates[i].emitter.y] for i in near)
    tree = KDTree(coords)
    v_max = maximum(_position_variance(estimates[i].emitter) for i in near)

    candidates = Dict{Tuple{Int,Int}, Vector{Tuple{Int,Int}}}()     # by pair of partitions
    for (k, i) in enumerate(near)
        a = estimates[i]
        gate = 2 * sqrt(_position_variance(a.emitter) + v_max)       # the largest a can have
        for j in near[inrange(tree, view(coords, :, k), gate)]
            b = estimates[j]
            a.partition < b.partition && _same_emitter(a, b, held, margin) || continue
            push!(get!(candidates, (a.partition, b.partition), Tuple{Int,Int}[]), (i, j))
        end
    end

    matched = Tuple{Float64,Int,Int}[]
    for pairs in values(candidates)
        rows = sort!(unique(first.(pairs)))
        cols = sort!(unique(last.(pairs)))
        cost = ones(length(rows), length(cols))
        for (i, j) in pairs
            cost[searchsortedfirst(rows, i), searchsortedfirst(cols, j)] =
                _gate_distance(estimates[i].emitter, estimates[j].emitter)
        end
        assignment, _ = Hungarian.hungarian(cost)
        for (r, c) in enumerate(assignment)
            c > 0 && cost[r, c] < 1 && push!(matched, (cost[r, c], rows[r], cols[c]))
        end
    end

    # Three pieces can meet: join the pairs, closest first, unless that puts two emitters of one
    # partition into a group.
    group = Dict{Int, Vector{Int}}()
    for (_, i, j) in sort!(matched)
        g, h = get(group, i, [i]), get(group, j, [j])
        g === h && continue
        isdisjoint([estimates[k].partition for k in g], [estimates[k].partition for k in h]) || continue
        joined = sort!(vcat(g, h))
        for k in joined
            group[k] = joined
        end
    end
    return [g for (i, g) in sort!(collect(group); by = first) if i == first(g)]
end

"""
    combine_partitions(estimates, partitions, margin) -> Vector{Tuple{Int, Vector{Int}}}

Which emitters the whole field has, as `(estimate, members)` in the order of `estimates`.

An emitter that one partition reports is that partition's estimate, and `members` is empty. One
that several report rests on the union of the localizations of their estimates: `members` lists
each of them once, and the emitter is to be computed from them. So does one that several partitions
have found but each leaves to another, because their estimates lie on different sides of the cut;
it is returned if most of its localizations are in no emitter that is reported. `margin` (μm) is
the largest distance of two estimates of one emitter from partitions without copies.
"""
function combine_partitions(estimates::Vector{PartitionEstimate}, partitions, margin::Float64)
    sources = [e.is_core ? [i] : Int[] for (i, e) in enumerate(estimates)]
    in_reported = Set{Int}()
    for e in estimates
        e.is_core && any(partitions[e.partition].is_overlap) && union!(in_reported, e.members)
    end
    members_of(group) = sort!(union((estimates[i].members for i in group)...))
    for group in match_across_partitions(estimates, partitions, margin)
        reported = filter(i -> estimates[i].is_core, group)
        if isempty(reported)
            members = members_of(group)
            2 * count(in(in_reported), members) < length(members) && append!(sources[first(group)], group)
        elseif length(reported) > 1
            foreach(i -> empty!(sources[i]), reported)
            append!(sources[first(reported)], reported)
        end
    end
    return [(i, length(s) > 1 ? members_of(s) : Int[])
            for (i, s) in enumerate(sources) if !isempty(s)]
end

"""
    emitter_from_members(locs, members, id) -> Emitter2DFit

The emitter that the localizations `members` of `locs` give when they all belong to it.
"""
function emitter_from_members(locs, members, id::Int)
    precisions = precompute_loc_precisions(locs[members])
    return make_emitter(foldl(add_loc, precisions; init = empty_cluster(precisions)), id)
end
