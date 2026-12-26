using Test
using SMLMBaGoL
using SMLMData
using Random

# The table of emitters names what it holds: the number of localizations of each emitter, which
# run_bagol keeps in the field `photons`, is not a number of photons.

@testset "the emitter table gives the number of localizations under its name" begin
    Random.seed!(11)
    locs = [SMLMData.Emitter2DFit{Float64}(1 + 0.005randn(), 1 + 0.005randn(), 1000.0, 10.0,
                                           0.005, 0.005, 0.0, 0.0) for _ in 1:10]
    smld = SMLMData.BasicSMLD(locs, SMLMData.IdealCamera(1:32, 1:32, 0.1), 10, 1)
    result, diagnostics = run_bagol(smld; n_iterations = 1000, burn_in = 500,
                                    posterior_pixel_size = 0.0)
    @test length(result.emitters) == 1
    report = compute_report(result, diagnostics)
    lines = mktempdir() do dir
        redirect_stdout(() -> write_report(report; output_dir = dir), devnull)
        readlines(joinpath(dir, "emitters.csv"))
    end
    @test length(lines) == 2
    @test lines[1] == "x_um,y_um,sigma_x_um,sigma_y_um,sigma_xy,n_localizations"
    row = split(lines[2], ',')
    @test row[6] == "10"
    @test parse(Float64, row[1]) == result.emitters[1].x
    @test parse(Float64, row[3]) == result.emitters[1].σ_x
end
