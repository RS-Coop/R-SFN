using CUTEst, NLPModels
using SolverBenchmark: save_stats
using Distributed
using Statistics: mean

include("solvers/solvers.jl")

#=
CUTEst problems
=#
problem_filter = prob -> prob["regular"]==true

# problems = CUTEst.select(max_con=0, only_free_var=true, max_var=1000)
problems = CUTEst.select(contype="unc", custom_filter=problem_filter)
# problems = ["HAHN1LS"]
# problems = ["ROSENBR", "JUDGE"]
# problems = ["NELSONLS", "THURBERLS", "CERI651ALS"]
# problems = ["THURBERLS", "CERI651ALS"]
# problems = ["DMN37142LS", "DMN37143LS", "DMN15332LS", "HAHN1LS", "DMN15102LS", "DIAMON2DLS", "DJTL", "DMN15333LS", "DMN15103LS", "DIAMON3DLS"]

println("Running $(length(problems)) CUTEst problems...")
flush(stdout)

#=
Benchmark
=#

#=
Serial
=#
#=
itmax = Inf
time_limit = 600.0

stats = Dict(name => DataFrame(label=String[],
                                dim=Int[],
                                converged=Bool[],
                                iterations=Int[],
                                f_evals=Int[],
                                hvp_evals=Int[],
                                run_time=Float64[],
                                f_seq=Vector{Float64}[],
                                g_seq=Vector{Float64}[],
                                krylov_iterations=Vector{Float64}[],
                                relative_error=Float64[],
                                status=String[]) for name in cutest_solvers)

for i in eachindex(problems)
    println("Starting on problem $i: $(problems[i])...")

    nlp = CUTEstModel(problems[i])

    x0 = nlp.meta.x0
    f(x) = obj(nlp, x)
    fg!(g, x) = objgrad!(nlp, x, g)[1]
    H(x) = hess_op(nlp, x)

    dim = length(x0)

    println("Problem dimension: $dim")

    flush(stdout)

    min = Inf
    stats_temp = Array{SFNStats}(undef, length(cutest_solvers))

    for (k, key) in enumerate(cutest_solvers)
        println(labels[key])
        flush(stdout)

        try
            solver_stats = solvers[key](copy(x0), f, fg!, H, itmax=itmax, time_limit=time_limit)
        catch
            solver_stats = SFNStats(Float64)
            push!(solver_stats.f_seq, f(x0))
            push!(solver_stats.g_seq, Inf)
            push!(solver_stats.krylov_iterations, 0)
            solver_stats.status = "Optimizer failure"
        end

        solver_min = solver_stats.f_seq[end]

        if solver_min < min
            min = solver_min
        end

        #remove some info
        solver_stats.f_seq = [solver_stats.f_seq[1], solver_min]
        solver_stats.g_seq = [solver_stats.g_seq[1], solver_stats.g_seq[end]]
        solver_stats.krylov_iterations = [mean(solver_stats.krylov_iterations)]

        stats_temp[k] = solver_stats
    end

    for (k, key) in enumerate(cutest_solvers)
        solver_min = stats_temp[k].f_seq[end]

        re = abs(solver_min-min)/min

        update_stats!(stats[key], stats_temp[k], (:label, problems[i]), (:relative_error, re), (:dim, dim))
    end

    finalize(nlp)
end
=#
#=
Parallel
=#

stats = Dict(name => DataFrame(label=String[],
                                dim=Int[],
                                converged=Bool[],
                                iterations=Int[],
                                f_evals=Int[],
                                hvp_evals=Int[],
                                run_time=Float64[],
                                f_seq=Vector{Float64}[],
                                g_seq=Vector{Float64}[],
                                krylov_iterations=Vector{Float64}[],
                                relative_error=Float64[],
                                status=String[]) for name in cutest_solvers)

broadcast(name -> finalize(CUTEstModel(name)), problems)

addprocs(32; exeflags=["--project", "--heap-size-hint=4G"])

@everywhere using CUTEst, NLPModels
@everywhere include("solvers/solvers.jl")
@everywhere function evalmodel(problem)

    itmax = Inf
    time_limit = 3600.0

    nlp = CUTEstModel(problem; decode=false)

    x0 = nlp.meta.x0
    f(x) = obj(nlp, x)
    fg!(g, x) = objgrad!(nlp, x, g)[1]
    H(x) = hess_op(nlp, x)

    d = Dict(name=>SFNStats(typeof(x0[1])) for name in cutest_solvers)

    min = Inf

    for key in cutest_solvers
        solver_stats = SFNStats(Float64)
        # try
        solver_stats = solvers[key](copy(x0), f, fg!, H, itmax=itmax, time_limit=time_limit, atol=1e-2, rtol=1e-3)
        # catch
            # push!(solver_stats.f_seq, f(x0))
            # push!(solver_stats.g_seq, Inf)
            # push!(solver_stats.krylov_iterations, 0)
            # solver_stats.status = "Optimizer failure"
        # end

        solver_min = solver_stats.f_seq[end]

        if solver_min < min
            min = solver_min
        end

        #remove some info
        solver_stats.f_seq = [solver_stats.f_seq[1], solver_min]
        solver_stats.g_seq = [solver_stats.g_seq[1], solver_stats.g_seq[end]]
        solver_stats.krylov_iterations = [mean(solver_stats.krylov_iterations)]

        d[key] = solver_stats
    end

    finalize(nlp)

    return d, problem, min, length(x0)
end

prob_stats = pmap(evalmodel, problems)

for (d, name, min, dim) in prob_stats

    for (solver, solver_stats) in d

        solver_min = solver_stats.f_seq[end]
        re = abs(solver_min-min)/min

        update_stats!(stats[solver], solver_stats, (:label, name), (:relative_error, re), (:dim, dim))

    end
end

#=
Save
=#

save_stats(stats, "logs/data/cutest", force=true)
