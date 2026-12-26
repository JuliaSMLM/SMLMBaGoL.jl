# Spatial utilities for dimension-agnostic coordinate access

# Abstract model types (defined early for CollapsedState and dispatch)
"""Base type for spatial prior models (FlatSpatial, LocmixSpatial)."""
abstract type AbstractSpatialModel end
"""Base type for allocation models (DMAllocation, DecoupledAllocation)."""
abstract type AbstractAllocationModel end
"""Base type for cluster sufficient statistics (ClusterStats, MultiClusterStats)."""
abstract type AbstractClusterStats end
"""Base type for per-loc precomputed contributions (LocPrecision, MultiLocPrecision)."""
abstract type AbstractLocPrecision end

"""
    get_coords(loc)

Extract coordinates as a static vector. Works with any emitter type.
"""
get_coords(loc::SMLMData.Emitter2DFit) = SVector(loc.x, loc.y)
get_coords(loc::SMLMData.Emitter3DFit) = SVector(loc.x, loc.y, loc.z)

# Generic fallback for any AbstractEmitter with x, y fields
function get_coords(loc::SMLMData.AbstractEmitter)
    if hasproperty(loc, :z)
        return SVector(loc.x, loc.y, loc.z)
    else
        return SVector(loc.x, loc.y)
    end
end

"""
    _require_2d(locs, caller)

Internal: refuse localizations that carry a z coordinate. `run_bagol`'s pipeline
(partitioning, MAP-N, boundary merge, posterior image, `Emitter2DFit` output) is
2D, so a 3D fit would otherwise be grouped on x, y alone and come back without z,
merging molecules that differ only in depth. 3D is decided by the presence of a
`z` field, not by one emitter type, so any 3D fit type (SMLMData's
`Emitter3DFit`, a fitter's own 3D type) is refused the same way.
"""
function _require_2d(locs::AbstractVector, caller::AbstractString)
    T = eltype(locs)
    bad = if isconcretetype(T)
        hasfield(T, :z) ? T : nothing
    else
        i = findfirst(l -> hasproperty(l, :z), locs)
        i === nothing ? nothing : typeof(locs[i])
    end
    bad === nothing && return nothing
    _throw_3d(bad, caller)
end

# A fit that measured nothing, as fitters such as GaussMLE mark it.
_failed_fit(l) = l.σ_x == Inf || l.σ_y == Inf

"""
    _rows_without_failed_fits(locs, caller) -> Union{Nothing, Vector{Int}}

Internal: the rows of `locs` that are not marked as failed fits (an infinite σ_x or σ_y), or
`nothing` when that is all of them. One warning counts the rows left out, as SMLMFrameConnection
does, and says so when they are more than a tenth.
"""
function _rows_without_failed_fits(locs::AbstractVector, caller::AbstractString)
    any(_failed_fit, locs) || return nothing
    keep = findall(!_failed_fit, locs)
    n, left_out = length(locs), length(locs) - length(keep)
    many = 10 * left_out > n ? " That is more than a tenth of them: check the fits." : ""
    @warn "$caller: $left_out of $n localizations left out: their σ_x or σ_y is infinite, as a " *
          "fitter marks a failed fit.$many"
    return keep
end

# `smld` with only these rows; its metadata is shared.
_smld_rows(smld::SMLMData.SMLD, rows) = SMLMData.BasicSMLD(smld.emitters[rows], smld.camera,
    smld.n_frames, smld.n_datasets,
    hasproperty(smld, :metadata) ? smld.metadata : Dict{String, Any}())

"""
    _require_valid_fits(locs, caller; zero_sigma=false)

Internal: refuse other impossible fits at the entry points. Every position must be finite, every σ
finite and positive, and σ_xy small enough for the covariance to be positive definite. One
NaN σ used to stop the `:locmix` run with an `InexactError` and to make `:ipp` return one
emitter per localization without an error. The message gives the count and the first index.
`zero_sigma=true` lets σ = 0 pass, for the check before `se_adjust` adds τ² to σ².
"""
function _require_valid_fits(locs::AbstractVector, caller::AbstractString; zero_sigma::Bool=false)
    bad = findall(l -> !_valid_fit(l, zero_sigma), locs)
    isempty(bad) && return nothing
    i = first(bad); l = locs[i]
    throw(ArgumentError("$caller: $(length(bad)) of $(length(locs)) localizations are not valid " *
        "fits; the first is index $i (x=$(l.x), y=$(l.y), σ_x=$(l.σ_x), σ_y=$(l.σ_y), " *
        "σ_xy=$(get_cov_xy(l))). Positions must be finite, σ finite and positive, and " *
        "|σ_xy| < σ_x·σ_y. Remove them before grouping, e.g. with a filter on σ."))
end

function _valid_fit(l, zero_sigma::Bool)
    σok(σ) = isfinite(σ) && (σ > 0 || (zero_sigma && σ == 0))
    c = get_cov_xy(l)
    ok = isfinite(l.x) && isfinite(l.y) && σok(l.σ_x) && σok(l.σ_y) &&
         (abs(c) < l.σ_x * l.σ_y || (zero_sigma && c == 0))
    ok && hasproperty(l, :z) || return ok
    return isfinite(l.z) && σok(l.σ_z)
end

# Internal: the one refusal message for a 3D localization type reaching a 2D path
# (`_require_2d` at the entry points, the generic 2D `_loc_precision` underneath).
@noinline function _throw_3d(T::Type, caller::AbstractString = "BaGoL's 2D sampler")
    throw(ArgumentError("$caller supports 2D localizations only, but the input holds $T, " *
        "which carries a z coordinate. BaGoL would group on x and y alone and drop z, " *
        "merging molecules that differ only in depth. Convert to a 2D type " *
        "(e.g. SMLMData.Emitter2DFit) if dropping z is intended; the chain itself " *
        "(run_collapsed_chain with spatial_model=:flat or :ipp) runs 3D fits given as " *
        "SMLMData.Emitter3DFit."))
end

"""
    get_sigma(loc)

Extract uncertainty as a static vector. Works with any emitter type.
"""
get_sigma(loc::SMLMData.Emitter2DFit) = SVector(loc.σ_x, loc.σ_y)
get_sigma(loc::SMLMData.Emitter3DFit) = SVector(loc.σ_x, loc.σ_y, loc.σ_z)

# Generic fallback
function get_sigma(loc::SMLMData.AbstractEmitter)
    if hasproperty(loc, :σ_z)
        return SVector(loc.σ_x, loc.σ_y, loc.σ_z)
    else
        return SVector(loc.σ_x, loc.σ_y)
    end
end

"""
    mean_sigma(loc)

Compute geometric mean of uncertainties for precision weighting.
"""
mean_sigma(loc) = sqrt(prod(get_sigma(loc)))

"""
    get_cov_xy(loc)

Extract x-y covariance. Returns 0.0 for emitter types without covariance field.
Uses compile-time field check for zero overhead when field is absent.
"""
@generated function get_cov_xy(loc::T) where T<:SMLMData.AbstractEmitter
    if hasfield(T, :σ_xy)
        return :(loc.σ_xy)
    else
        return :(0.0)
    end
end

"""
    coords_matrix(locs)

Convert vector of localizations to coordinate matrix (dims × n_locs).
Used for building KDTree.
"""
function coords_matrix(locs::Vector{<:SMLMData.AbstractEmitter})
    if isempty(locs)
        return zeros(2, 0)
    end
    n = length(locs)
    ndims = length(get_coords(locs[1]))
    mat = zeros(ndims, n)
    for (i, loc) in enumerate(locs)
        mat[:, i] = get_coords(loc)
    end
    return mat
end

"""
    pairwise_distance(p1, p2)

Euclidean distance between two coordinate vectors.
"""
pairwise_distance(p1::SVector, p2::SVector) = sqrt(sum((p1 .- p2).^2))
pairwise_distance(p1::AbstractVector, p2::AbstractVector) = sqrt(sum((p1 .- p2).^2))

"""
    precision_weighted_distance(loc_i, loc_j)

Compute precision-weighted distance between two localizations.
d_eff = ||p_i - p_j|| / (σ_i + σ_j) where σ is geometric mean of uncertainties.
"""
function precision_weighted_distance(
    loc_i::SMLMData.AbstractEmitter,
    loc_j::SMLMData.AbstractEmitter
)
    d = pairwise_distance(get_coords(loc_i), get_coords(loc_j))
    σ_sum = mean_sigma(loc_i) + mean_sigma(loc_j)
    return d / σ_sum
end

# Squared lateral distance in units of the variance of the difference of the two positions:
# chi-squared with 2 degrees of freedom for two localizations of one emitter.
@inline _pair_distance²(a::SMLMData.AbstractEmitter, b::SMLMData.AbstractEmitter) =
    (a.x - b.x)^2 / (a.σ_x^2 + b.σ_x^2) + (a.y - b.y)^2 / (a.σ_y^2 + b.σ_y^2)
