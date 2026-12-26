using Test
using SMLMBaGoL
using Random

# The right-biased M-step on one grid, composed from the package's KS curve and pick rule.
rootsearch_mstep_rb(d, s2, grid, ix; ks_noise = 0.01, interpolate = false) =
    SMLMBaGoL._mstep_rb_pick(SMLMBaGoL._ks_rayleigh1_curve(d, s2, grid, ix), grid;
                             ks_noise, interpolate)

@testset "automatic se_adjust rejects censored finder results" begin
    # Synthetic finder results exercise the automatic-application policy without
    # a finder E-step or BaGoL run. A censored result must be rejected before its
    # tau_hat_um is even read.
    # `start`: the first grouping, with a scatter that chance does not explain
    # The later one, nearer the value found, does not decide.
    start(p) = [(; g_nm = 8.0, n_pairs = 11, p_chance = p), (; g_nm = 9.0, n_pairs = 11, p_chance = 1 - p)]
    many = start(1e-9)
    censored = (; censored = true, converged = false, tau_max_um = 0.05, instr = many)
    @test_throws ErrorException SMLMBaGoL._auto_se_adjust_from_finder(censored)
    @test_throws r"no self-consistent tau at or below tau_max_um=0\.05 μm \(censored at the cap\).*over-merging or a model mismatch.*numeric se_adjust \(μm\).*subset with estimate_se_adjust" SMLMBaGoL._auto_se_adjust_from_finder(censored)
    for converged in (true, false)
        found = (; censored = false, converged, tau_hat_um = 0.006, tau_max_um = 0.05,
                   start_overmerged = true, path_um = [(0.008, 0.007)], instr = many)
        @test SMLMBaGoL._auto_se_adjust_from_finder(found) == 0.006
    end
    # A start at or below the root breaks the method's premise: refused, with both numbers.
    below = (; censored = false, converged = true, tau_hat_um = 0.0093, tau_max_um = 0.05,
               start_overmerged = false, path_um = [(0.008, 0.0088)], instr = many)
    @test_throws r"refused its own estimate of 9\.3 nm.*started at 8\.0 nm.*larger start does not settle.*numeric se_adjust" SMLMBaGoL._auto_se_adjust_from_finder(below)
    # No E-step with a pair: there is nothing to estimate, and the start value is not applied.
    none = (; censored = false, converged = false, tau_hat_um = 0.008, tau_max_um = 0.05,
              start_overmerged = false, path_um = Tuple{Float64, Float64}[], instr = NamedTuple[])
    @test (@test_logs (:warn, r"cannot be estimated") SMLMBaGoL._auto_se_adjust_from_finder(none)) == 0.0
    # When the scatter is chance, the same two failures say nothing about tau: the run goes on
    # with the start of the search, neither the value found nor the cap.
    for failed in (merge(censored, (; start_overmerged = true, tau_hat_um = 0.05)), below)
        chance = merge(failed, (; instr = start(0.002)))
        @test (@test_logs (:warn, r"too little data.*goes on with 8\.0 nm") SMLMBaGoL._auto_se_adjust_from_finder(chance)) == 0.008
        @test_throws ErrorException SMLMBaGoL._auto_se_adjust_from_finder(merge(failed, (; instr = start(0.0005))))
    end
end

# The finder searches for the self-consistent τ g* = m(g*) (E-step + M-step).
# The tests drive the root search through its seam
# `_tau_root_search` with synthetic maps m(g): no BaGoL runs, no sim.
@testset "τ finder root search (synthetic maps)" begin
    grid = collect(0.0:0.1:14.0)
    function search(m, g0; max_steps = 12, tol = 0.1, root = nothing)
        result = SMLMBaGoL._tau_root_search(
            m, g0; grid_nm = grid, stop_tol_nm = tol, max_steps = max_steps)
        @test 0.0 ≤ result.tau_nm ≤ 14.0
        @test all(p -> 0.0 ≤ first(p) ≤ 14.0, result.path)
        @test result.bracket_nm isa Tuple{Float64, Float64}
        a, b = result.bracket_nm
        exact = any(p -> p[1] == p[2] == result.tau_nm, result.path)
        if all(isnan, result.bracket_nm)
            @test !result.converged || exact
        else
            @test 0.0 ≤ a < b ≤ 14.0
            @test a ≤ result.tau_nm ≤ b
            @test any(p -> p[1] == a && p[2] > a, result.path)
            @test any(p -> p[1] == b && p[2] < b, result.path)
            root === nothing || @test a ≤ root ≤ b
        end
        if result.converged && !exact
            @test isfinite(a) && isfinite(b)
            @test b - a ≤ 2tol
            root === nothing || @test abs(result.tau_nm - root) ≤ 2tol
        end
        result
    end
    affine(gs, s) = g -> gs + s * (g - gs)

    # Once bracketed, each new evaluation stays at least tol from both old ends.
    function check_minimum_steps(result, tol)
        for k in 2:length(result.path)
            previous = result.path[1:k - 1]
            a = maximum((g for (g, m) in previous if m > g); init = -Inf)
            b = minimum((g for (g, m) in previous if m < g); init = Inf)
            if isfinite(a) && isfinite(b) && b - a > 2tol
                g = first(result.path[k])
                @test a + tol - 1e-12 ≤ g ≤ b - tol + 1e-12
            end
        end
    end

    # Affine maps with slope s: a residual stop |m−g| ≤ tol sits tol/(1−s) from the
    # fixed point, on the side the iteration came from, so the old answer depended on g_start.
    for s in (0.6, 0.8), gs in (6.3, 3.7)
        results = [search(affine(gs, s), g0; root = gs) for g0 in (1.0, 3.0, 8.0, 14.0)]
        @test all(r -> r.converged, results)
        ts = [r.tau_nm for r in results]
        @test all(t -> abs(t - gs) ≤ 0.05, ts)
        @test maximum(ts) - minimum(ts) ≤ 0.05
    end

    # The point-resolution guard must shrink with the stopping tolerance so it
    # cannot reject the final bracket-closing steps as already evaluated.
    @testset "small-tolerance bracket regression" begin
        tol = 0.01
        found = search(affine(6.3, 0.8), 3.0; tol, root = 6.3, max_steps = 24)
        @test found.converged
        @test found.n_evals ≤ 24
        a, b = found.bracket_nm
        @test a ≤ 6.3 ≤ b
        # An evaluated exact root retains the existing immediate-stop behavior;
        # otherwise convergence requires a bracket no wider than 2tol.
        exact = any(p -> p[1] == p[2] == found.tau_nm, found.path)
        @test exact || b - a ≤ 2tol
    end

    @testset "affine tolerance sweep" begin
        for s in (0.6, 0.8), gs in (3.7, 6.3), g0 in (1.0, 3.0, 8.0, 14.0),
                tol in (0.01, 0.03, 0.1)
            @testset "s=$s, root=$gs, start=$g0, tol=$tol" begin
                found = search(affine(gs, s), g0; tol, root = gs, max_steps = 24)
                @test found.converged
                @test found.n_evals ≤ 24
                @test all(isfinite, found.bracket_nm)
                check_minimum_steps(found, tol)
            end
        end
    end

    r = search(affine(6.3, 0.8), 14.0)
    @test r.converged
    @test length(r.method_path) == r.n_evals == length(r.path)
    @test r.method_path[1] === :start

    # Without a usable secant, small residuals probe 2tol in either direction
    # after the separated second point. Equal residuals leave the slope unresolved.
    for direction in (-1, 1)
        rp = search(g -> g + direction * 0.125, 7.0; tol = 0.125, max_steps = 3)
        @test first.(rp.path) == [7.0, 7.0 + direction * 0.5, 7.0 + direction * 0.75]
        @test rp.method_path == [:start, :jump, :jump]
        @test !rp.converged
    end

    # Small tolerances must not stall or exhaust the cap on a flat residual;
    # an unevaluated grid end must still be tried when it is near the last point.
    for (g0, root, tol) in ((3.0, 6.0, 0.01), (13.28, 14.0, 0.1))
        rp = search(g -> min(g + 0.125, root), g0; tol, root)
        @test rp.converged
        @test rp.tau_nm == root
        @test rp.n_evals ≤ 12
        @test last(rp.path) == (root, root)
    end
    # The same grid-end exception applies at the lower bound.
    bottom = search(g -> max(g - 0.125, 0.0), 0.72; root = 0.0)
    @test bottom.converged
    @test bottom.tau_nm == 0.0
    @test bottom.n_evals ≤ 12
    @test last(bottom.path) == (0.0, 0.0)

    # The bracket secant slope gives no distance bound across this kink. In
    # particular, start 7 used to return 6.507 nm with converged=true (tol = 0.1).
    # The shallow side needs more than the default 12 E-steps to close its bracket.
    kink(g) = min(0.999g + 0.0079, 6.901)
    for g0 in (1.0, 7.0, 14.0)
        rk = search(kink, g0; max_steps = 32, root = 6.901)
        @test rk.converged
        @test abs(rk.tau_nm - 6.901) ≤ 0.2
        check_minimum_steps(rk, 0.1)
    end
    kink_capped = search(kink, 1.0; root = 6.901)
    @test !kink_capped.converged
    @test kink_capped.n_evals == 12

    # Strong curvature, with a unique fixed point in the grid: the other root
    # is -0.5 nm. A root at 6.3 with these coefficients would have two grid roots.
    curved(g) = 1.5 + 0.9 * (g - 1.5) - 0.05 * (g - 1.5)^2
    @test all(g -> 0.0 ≤ curved(g) ≤ 14.0, grid)
    for g0 in (0.0, 1.0, 7.0, 14.0)
        rs = search(curved, g0; root = 1.5)
        @test rs.converged
        @test abs(rs.tau_nm - 1.5) ≤ 0.2
        check_minimum_steps(rs, 0.1)
    end

    # Additive E-step/M-step noise ±0.05 nm: starts below and above still agree.
    noisy(gs, s, seed) = (rng = MersenneTwister(seed); g -> gs + s * (g - gs) + 0.05 * (2rand(rng) - 1))
    for s in (0.6, 0.8), seed in (1, 2, 3)
        ts = [search(noisy(6.3, s, seed), g0).tau_nm for g0 in (3.0, 14.0)]
        @test abs(ts[1] - ts[2]) ≤ 0.2
        @test all(t -> abs(t - 6.3) ≤ 0.35, ts)
    end

    # Zero residual at the start: the start is the root.
    r0 = search(affine(6.0, 0.8), 6.0)
    @test abs(r0.tau_nm - 6.0) ≤ 0.05
    @test r0.converged
    @test all(isnan, r0.bracket_nm)                # exact root before any bracket

    # Root near the grid bottom (τ = 0.3 nm) and at the grid top.
    for g0 in (2.0, 8.0)
        @test abs(search(affine(0.3, 0.8), g0; root = 0.3).tau_nm - 0.3) ≤ 0.05
    end
    top = g -> min(14.0, 15.0 + 0.8 * (g - 15.0))      # fixed point beyond the grid: clamps at 14
    @test abs(search(top, 3.0).tau_nm - 14.0) ≤ 0.05

    # Cap exhaustion is reported, with a finite estimate inside the grid.
    rc = search(affine(6.3, 0.8), 3.0; max_steps = 2)
    @test !rc.converged
    @test rc.n_evals ≤ 2
    @test isfinite(rc.tau_nm) && 0.0 ≤ rc.tau_nm ≤ 14.0
    @test all(isnan, rc.bracket_nm)
    # Even an unconverged bracket is reported, with its interpolated estimate.
    rb = search(kink, 7.0; max_steps = 2, root = 6.901)
    @test !rb.converged
    @test rb.bracket_nm == (6.5, 7.0)
    @test rb.tau_nm ≈ 6.5 + (kink(6.5) - 6.5) /
        ((kink(6.5) - 6.5) - (kink(7.0) - 7.0)) * 0.5

    # A patch of unresolved slope around the root (noise flips the sign of the local slope).
    patch(g) = affine(6.3, 0.8)(g) + (abs(g - 6.3) < 0.3 ? 0.15 * sin(40g) : 0.0)
    for g0 in (3.0, 14.0)
        @test abs(search(patch, g0).tau_nm - 6.3) ≤ 0.3
    end

    # An empty E-step ends the search without a convergence claim.
    re = search(g -> nothing, 8.0)
    @test !re.converged && re.n_evals == 0 && re.tau_nm == 8.0
    for (g0, bounded_start) in ((20.0, 14.0), (-1.0, 0.0))
        bounded = search(affine(6.3, 0.8), g0; root = 6.3)
        @test bounded.converged
        @test first(bounded.path)[1] == bounded_start
        for empty_m in (nothing, NaN)
            seen = Float64[]
            empty_result = search(g -> (push!(seen, g); empty_m), g0)
            @test seen == [bounded_start]
            @test !empty_result.converged && empty_result.n_evals == 0
            @test empty_result.tau_nm == bounded_start
            @test all(isnan, empty_result.bracket_nm)
        end
        zero_seen = Float64[]
        zero = search(g -> (push!(zero_seen, g); g), g0; max_steps = 0)
        @test isempty(zero_seen)
        @test !zero.converged && zero.n_evals == 0
        @test zero.tau_nm == bounded_start
    end
    # A nonfinite M-step is not an estimate.
    calls = Ref(0)
    rn = search(g -> (calls[] += 1; calls[] == 2 ? NaN : affine(6.3, 0.8)(g)), 14.0)
    @test !rn.converged
    @test isfinite(rn.tau_nm)
end

# The CI must pick the same nearest grouping while retaining at most three E-steps.
@testset "τ finder bounded grouping retention" begin
    grid = collect(0.0:0.1:14.0)
    for g0 in (3.0, 14.0), cap in (1, 2, 12)
        evals = NamedTuple[]
        function evalm(g)
            m = g - 0.5 * tanh(g - 6.3)
            e = (; g, m, d = [g], s2 = [g^2], pos = [(g, g)])
            SMLMBaGoL._keep_finder_eval!(evals, e)
            @test 1 ≤ length(evals) ≤ 3
            @test last(evals) === e
            m
        end
        found = SMLMBaGoL._tau_root_search(evalm, g0; grid_nm = grid,
            stop_tol_nm = 0.001, max_steps = cap)
        if cap == 12
            @test length(found.path) > length(evals)
        end
        g_nearest = first(found.path[argmin([abs(g - found.tau_nm) for (g, _) in found.path])])
        kept = SMLMBaGoL._select_finder_eval(evals, found.tau_nm, false)
        @test kept.g == g_nearest
        @test kept.d == [g_nearest]
        @test kept.s2 == [g_nearest^2]
        @test kept.pos == [(g_nearest, g_nearest)]
    end

    # An exact root keeps both bracket ends plus the latest grouping; the next
    # E-step releases that latest grouping as soon as it is superseded.
    evals = NamedTuple[]
    for (g, m) in ((4.0, 5.0), (8.0, 7.0), (6.0, 6.0))
        SMLMBaGoL._keep_finder_eval!(evals, (; g, m, d = [g]))
    end
    @test [e.g for e in evals] == [4.0, 8.0, 6.0]
    SMLMBaGoL._keep_finder_eval!(evals, (; g = 6.5, m = 6.2, d = [6.5]))
    @test [e.g for e in evals] == [4.0, 6.5]
end

@testset "τ finder censored grouping selection after pruning" begin
    evals = NamedTuple[]
    for (g, m) in ((8.0, 6.45), (6.45, 4.59))
        SMLMBaGoL._keep_finder_eval!(evals,
            (; g, m, d = [g], s2 = [g^2], pos = [(g, g)]))
    end
    @test [e.g for e in evals] == [6.45]          # the original 8 nm grouping was pruned
    censoring = (; g = 4.59, m = 50.0, d = [4.59], s2 = [4.59^2], pos = [(4.59, 4.59)])
    SMLMBaGoL._keep_finder_eval!(evals, censoring)
    @test [e.g for e in evals] == [6.45, 4.59]

    # The cap is nearer the older retained grouping, but censoring must select
    # the latest E-step's pair arrays for the CI, KS, diagnostics and bootstrap.
    selected = SMLMBaGoL._select_finder_eval(evals, 50.0, true)
    @test selected === censoring
    @test selected.d === censoring.d
    @test selected.s2 === censoring.s2
    @test selected.pos === censoring.pos
    @test SMLMBaGoL._select_finder_eval(evals, 50.0, false) === first(evals)
    @test SMLMBaGoL._select_finder_eval(evals, 4.8, false) === censoring
    for censored in (false, true)
        @test SMLMBaGoL._select_finder_eval(NamedTuple[], 50.0, censored) === nothing
    end
end

@testset "right-biased M-step ignores nonfinite KS points" begin
    grid = [0.0, 1.0, 2.0, 3.0]
    ks = [NaN, 0.2, 0.1, 0.3]
    for interpolate in (false, true)
        picked = SMLMBaGoL._mstep_rb_pick(ks, grid; ks_noise = 0.05, interpolate)
        without_zero = SMLMBaGoL._mstep_rb_pick(ks[2:end], grid[2:end];
            ks_noise = 0.05, interpolate)
        @test picked == without_zero
        @test picked ≈ (interpolate ? 2.25 : 2.0)
        @test isnan(SMLMBaGoL._mstep_rb_pick(fill(NaN, 4), grid; interpolate))
        @test isnan(SMLMBaGoL._mstep_rb_pick([NaN, Inf, -Inf, NaN], grid; interpolate))
    end

    # Nonfinite points also carry no information at a threshold crossing;
    # interpolate using the neighboring finite samples on either side.
    for missing_ks in (NaN, Inf, -Inf)
        @test SMLMBaGoL._mstep_rb_pick([NaN, 0.1, missing_ks, 0.3], grid;
            ks_noise = 0.05, interpolate = true) ≈ 1.5
    end

    # At τ=0 this degenerate pair produces 0/0 and hence NaN KS. The remaining
    # finite KS values all qualify, so extension must reach the cap and censor.
    d = [0.0]; s2 = [0.0]
    initial_grid = collect(0.0:0.1:1.0)
    step = SMLMBaGoL._mstep_rb_ext(d, s2, initial_grid, eachindex(d); cap_nm = 2.0)
    @test !(isfinite(step.m) && !step.censored)
    @test step.censored
    @test step.m == last(step.grid) == 2.0
    @test initial_grid == collect(0.0:0.1:1.0)
end

# The M-step locates the KS-threshold crossing between grid points; the grid rule is
# the interpolate=false default.
@testset "right-biased M-step interpolation" begin
    rng = MersenneTwister(20261025)
    n = 4000
    s2 = fill(2 * 13.0^2, n)
    d = sqrt.(-2 .* log.(rand(rng, n))) .* sqrt.(s2 .+ 2 * 6.0^2)
    grid = collect(0.0:0.1:14.0)
    ix = eachindex(d)
    mg = rootsearch_mstep_rb(d, s2, grid, ix)
    @test rootsearch_mstep_rb(d, s2, grid, ix; interpolate = false) == mg
    mi = rootsearch_mstep_rb(d, s2, grid, ix; interpolate = true)
    @test mg ≤ mi ≤ mg + 0.1
    ks = [SMLMBaGoL._ks_rayleigh1(d, s2, τ, ix) for τ in grid]
    thr = minimum(ks) + 0.01
    # the KS curve at the interpolated τ sits on the threshold
    @test abs(SMLMBaGoL._ks_rayleigh1(d, s2, mi, ix) - thr) ≤ 5e-4
    # a coarse grid: the interpolated crossing lies in the interval above the grid rule's
    # point and stays near the fine-grid crossing
    coarse = collect(0.0:0.5:14.0)
    mgc = rootsearch_mstep_rb(d, s2, coarse, ix)
    mic = rootsearch_mstep_rb(d, s2, coarse, ix; interpolate = true)
    @test mgc ≤ mic ≤ mgc + 0.5
    @test abs(mic - mi) ≤ 0.25
    # no interpolation when the last qualifying point is the grid end
    @test rootsearch_mstep_rb(d, s2, grid, ix; ks_noise = 1.0, interpolate = true) == last(grid)
end

@testset "right-biased M-step adaptive grid extension" begin
    rng = MersenneTwister(20261028)
    n = 4000
    s2 = fill(2 * 13.0^2, n)
    z = sqrt.(-2 .* log.(rand(rng, n)))
    d16 = z .* sqrt.(s2 .+ 2 * 16.0^2)
    d6 = z .* sqrt.(s2 .+ 2 * 6.0^2)
    grid = collect(0.0:0.1:14.0)
    original = copy(grid)
    full_grid = collect(0.0:0.1:50.0)
    ix = eachindex(d16)
    full_m = rootsearch_mstep_rb(d16, s2, full_grid, ix; interpolate = true)

    @testset "extends above the initial grid" begin
        step = SMLMBaGoL._mstep_rb_ext(d16, s2, grid, ix; cap_nm = 50.0)
        @test !step.censored
        @test abs(step.m - full_m) ≤ 0.5
        @test last(step.grid) ≥ 16.0
        @test step.grid[eachindex(grid)] == original
        @test grid == original
    end

    @testset "keeps a sufficient initial grid" begin
        step = SMLMBaGoL._mstep_rb_ext(d6, s2, grid, ix; cap_nm = 50.0)
        @test !step.censored
        @test step.grid == grid == original
        @test step.m == rootsearch_mstep_rb(d6, s2, grid, ix; interpolate = true)
    end

    @testset "censors at the exact cap" begin
        small_grid = collect(0.0:0.1:10.0)
        for cap in (12.0, 12.037, 12.1)
            step = SMLMBaGoL._mstep_rb_ext(d16, s2, small_grid, ix; cap_nm = cap)
            @test step.censored
            @test step.m == last(step.grid) == cap
            @test all(≤(cap), step.grid)
            @test all(>(0), diff(step.grid))
            @test small_grid == collect(0.0:0.1:10.0)
        end
    end

    @testset "root search uses its extended range" begin
        function evalm(g)
            step = SMLMBaGoL._mstep_rb_ext(d16, s2, grid, ix; cap_nm = 50.0)
            step.censored ? nothing : step.m
        end
        for start in (8.0, 20.0, 60.0, -1.0)
            found = SMLMBaGoL._tau_root_search(evalm, start; grid_nm = grid,
                range_nm = (0.0, 50.0), stop_tol_nm = 0.1, max_steps = 12)
            @test found.converged
            @test abs(found.tau_nm - full_m) ≤ 0.5
            @test first(found.path)[1] == clamp(start, 0.0, 50.0)
            @test all(p -> 0.0 ≤ first(p) ≤ 50.0, found.path)
            @test grid == original
        end
    end

    @testset "censored M-step cannot become a root" begin
        small_grid = collect(0.0:0.1:10.0)
        function eval_censored(g)
            step = SMLMBaGoL._mstep_rb_ext(d16, s2, small_grid, ix; cap_nm = 12.0)
            step.censored ? nothing : step.m
        end
        for start in (8.0, 12.0)
            found = SMLMBaGoL._tau_root_search(eval_censored, start; grid_nm = small_grid,
                range_nm = (0.0, 12.0), stop_tol_nm = 0.1, max_steps = 12)
            @test !found.converged
            @test found.n_evals == 0
            @test found.tau_nm == start
        end
    end
end

# Each evaluation is a full BaGoL run, so the number of evaluations is the finder's cost.
# Budgets are the current counts on constructed maps (affine and kinked, slopes 0.3-0.8);
# the root search before its bracket-closing steps took up to 10 on the same maps.
@testset "τ root search evaluation budget (constructed maps)" begin
    grid = collect(0.0:0.1:14.0)
    affine(gs, s) = g -> gs + s * (g - gs)
    kinked(gs, s1, s2, knee) =
        g -> g <= knee ? gs + s1 * (g - gs) : gs + s1 * (knee - gs) + s2 * (g - knee)
    cases = Tuple{Function, Float64, Int}[
        (affine(gs, s), gs, 4) for s in (0.6, 0.8) for gs in (3.7, 6.3)]
    append!(cases, [(kinked(5.2, 0.7, 0.4, 9.0), 5.2, 6),
                    (kinked(7.2, 0.56, 0.78, 10.0), 7.2, 5),
                    (kinked(5.0, 0.78, 0.3, 7.0), 5.0, 6)])
    for (m, root, budget) in cases, start in (3.0, 8.0, 14.0), tol in (0.1, 0.03, 0.01)
        found = SMLMBaGoL._tau_root_search(m, start; grid_nm = grid, stop_tol_nm = tol,
            max_steps = 24)
        @test found.converged
        @test abs(found.tau_nm - root) ≤ 2tol
        @test found.n_evals ≤ budget
    end
end
