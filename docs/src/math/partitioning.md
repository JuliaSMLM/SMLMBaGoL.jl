```@meta
CurrentModule = SMLMBaGoL
```

# Large-Dataset Partitioning

[`run_bagol`](@ref) splits large data into independent partitions before sampling, runs them
in parallel, and stitches the boundaries back together (`partition.jl`, `partitioned.jl`).
This is what lets BaGoL scale to full fields of view.

## Precision-weighted DBSCAN

[`partition_locs`](@ref) joins two localizations into the same partition when their
separation is small **relative to their uncertainties**:

```math
\frac{\lVert \mathbf{p}_i - \mathbf{p}_j \rVert}{\sigma_i + \sigma_j} < \texttt{partition\_sigma},
\qquad \sigma_i = \sqrt{\sigma_{x,i}\,\sigma_{y,i}},
```

so `partition_sigma` is a threshold in summed-σ units (default 3). A KD-tree over a loose
Euclidean bound supplies candidates, which are then filtered by the exact test above. With
the default `min_size = 0`, every point is a core point, so this is single-linkage
clustering at the σ-normalized threshold.

!!! note "On the name"
    Despite "precision-weighted," the criterion *divides* by the σ-sum: larger σ (lower
    precision) makes two localizations *more* likely to share a partition. It is a
    σ-normalized distance, chosen so that uncertain localizations are grouped conservatively.

![Localizations colored by partition](../assets/partition_field.png)

*A field of localizations colored by partition assignment. Each color is an independent
BaGoL run; the partitioning follows the data's natural gaps.*

## METIS splitting of oversized partitions

Any partition above `max_partition_size` (default 1000; raise it with many localizations per emitter, see the [guide](../guide.md)) is divided by **METIS** ``k``-way
partitioning on a precision-weighted ``k``-nearest-neighbor affinity graph, keeping every
MCMC run bounded in size without cutting through dense regions. A partition no wider than about
one emitter is not cut: every piece would hold the same emitter.

## Boundary deduplication

Each piece of a cut partition also holds **copies** of its neighbors' localizations within
`partition_sigma` × the median ``\sigma`` of its own, so both pieces see an emitter on their cut
whole or nearly so, and both estimate it. A piece reports the emitters most of whose localizations
are its own. The two estimates differ a little, so near a cut this rule can report an
emitter twice, or leave it to the other piece on both sides. [`run_bagol`](@ref) repairs both where
it can tell. A few extra emitters remain, where the two pieces group the same localizations
differently: in simulated grids of 225 emitters cut into five pieces, 1 to 4 more were returned than
there are, and none in the same grids left whole.

Localizations within `partition_sigma` × the median ``\sigma`` of another piece, or of the
bounding box of an uncut partition, are flagged, and the estimates near them are compared across
each pair of partitions. Two estimates are of the same emitter when they pass a ``2\sigma`` gate

```math
\lVert \mathbf{p}_i - \mathbf{p}_j \rVert < 2\sqrt{\sigma_{x,i}^2 + \sigma_{y,i}^2 + \sigma_{x,j}^2 + \sigma_{y,j}^2}
```

and, of the localizations in either estimate that both pieces hold, **more than half are in both
estimates**. The gate alone would also join two emitters that lie closer than about
``4\sigma/\sqrt{n}``, one on each side of the cut, although both pieces have told them apart.
Where the two hold none of these localizations in common (`overlap = 0.0`, or partitions that were
never cut) there is nothing to compare, and the gate decides, up to a distance of `partition_sigma`
× the median ``\sigma``. **Hungarian assignment** on the distance in units
of the gate pairs the estimates one to one.

An emitter that both pieces report, or that both have found and neither reports, is computed once
more from the union of the localizations of its estimates, each counted once: with
``U = S_i \cup S_j``,

```math
\Lambda = \sum_{l \in U} \Sigma_l^{-1}, \qquad
\hat{\mathbf{p}} = \Lambda^{-1} \sum_{l \in U} \Sigma_l^{-1} \mathbf{x}_l, \qquad
\Sigma = \Lambda^{-1}, \qquad n = |U| .
```

One that neither reports is returned only if most of its localizations are in no reported emitter.
An emitter that one piece reports keeps that piece's estimate. The count per iteration, the
posterior image and the learned ``\mu`` and shape do not use this merge: the first two weigh each
cluster by the share of its localizations that are core in its piece, and the third leaves out
clusters that hold copies.

![Boundary deduplication across partitions](../assets/partition_dedup.png)

*Two adjacent partitions sharing an overlap band; a true emitter detected in both is matched
and merged into one.*

## Synchronization

Partitions run as spawned tasks (`Threads.@spawn`), but the [hierarchical updates](hierarchical.md) are
**global**: every `sync_interval` iterations the tasks join and ``\mu`` / shape are updated
from the pooled counts across all partitions, so the whole field shares one learned count
distribution. Run with `julia --threads=auto` to use the parallelism.
