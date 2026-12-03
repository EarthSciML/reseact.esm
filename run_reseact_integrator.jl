#!/usr/bin/env julia
# julia --project=integrator-jl run_reseact_integrator.jl [plan DIR | run DIR]
using EarthSciIntegrator

const RESEACT_CONFIG = joinpath(@__DIR__, "reseact.run.json")
const RESEACT_MODEL = joinpath(@__DIR__, "reseact.esm")

function plan_reseact(dir; config = get(ENV, "RESEACT_CONFIG", RESEACT_CONFIG), tspan = nothing)
    println("Planning ", config)
    flush(stdout)
    seconds = @elapsed write_plan(plan(config; tspan), dir)
    println("Planned in ", round(seconds; digits = 2), " s")
    return dir
end

# Read the named state blocks in the plan's own layout. Checkpoints already
# contain every macro boundary, including the initial and final states.
function write_digest(io, run, variables)
    o3, oh, no2, mass = (variables[name] for name in
        ("SuperFast.O3", "SuperFast.OH", "SuperFast.NO2", "Transport3D.m"))
    println(io, "t,hours,o3_min,o3_mean,o3_max,oh_max,no2_mean,m_min")
    for c in run.checkpoints
        ozone = view(c.u, o3)
        row = (c.t, c.t / 3600, minimum(ozone), sum(ozone) / length(o3), maximum(ozone),
               maximum(view(c.u, oh)), sum(view(c.u, no2)) / length(no2), minimum(view(c.u, mass)))
        println(io, join(row, ','))
    end
end

function build_reseact(dir; model = RESEACT_MODEL,
                       cache_root = get(ENV, "EARTHSCIDATADIR", joinpath(@__DIR__, "logs", "integrator-data")))
    return build_plan_run(dir; model, cache_root, threads = Threads.nthreads())
end

function run_reseact(dir; model = RESEACT_MODEL, csv = get(ENV, "RESEACT_CSV", ""),
                     checkpoint_dir = get(ENV, "RESEACT_CHECKPOINT_DIR", nothing))
    println("Building ", dir)
    flush(stdout)
    build_s = @elapsed run, pp = build_reseact(dir; model)
    println("Built ", length(run.u0), " states in ", round(build_s; digits = 2),
            " s. Integrating ", run.tspan, " with ", Threads.nthreads(), " Julia threads.")
    flush(stdout)
    solve_s = @elapsed forward!(run; checkpoint_dir)
    run.retcode == "Success" || error("Forward solve ended with $(run.retcode): $(run.failure)")
    all(isfinite, run.u) || error("Nonfinite final state")
    vars = Dict(pp.prob.variables)
    o3 = view(run.u, vars["SuperFast.O3"])
    println("Solved t=", run.tspan, " in ", round(solve_s; digits = 2), " s",
            " (", run.accepted, " accepted, ", run.rejected, " rejected). Final mean O3 = ",
            sum(o3) / length(o3), " ppb")
    isempty(csv) || open(io -> write_digest(io, run, vars), csv, "w")
    return run
end

function requested_tspan()
    haskey(ENV, "RESEACT_T0") || haskey(ENV, "RESEACT_SOLVE_SECS") || return nothing
    start = parse(Float64, get(ENV, "RESEACT_T0", "5400"))
    duration = parse(Float64, get(ENV, "RESEACT_SOLVE_SECS", "604800"))
    return (start, start + duration)
end

if abspath(PROGRAM_FILE) == @__FILE__
    usage = "Usage: run_reseact_integrator.jl [plan DIR | run DIR]"
    if isempty(ARGS)
        mktempdir(dir -> run_reseact(plan_reseact(dir; tspan = requested_tspan())))
    elseif length(ARGS) == 2 && ARGS[1] == "plan"
        plan_reseact(ARGS[2]; tspan = requested_tspan())
    elseif length(ARGS) == 2 && ARGS[1] == "run"
        run_reseact(ARGS[2])
    elseif ARGS == ["--help"]
        println(usage)
    else
        error(usage)
    end
end
