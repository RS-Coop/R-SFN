using CUTEst, NLPModels
using SolverBenchmark: save_stats
using Distributed

include("solvers/solvers.jl")

#=
CUTEst problems
=#

# problems = CUTEst.select(max_con=0, only_free_var=true, max_var=1000)
problems = CUTEst.select(contype="unc")
# problems = ["ROSENBR", "JUDGE"]

println("Running $(length(problems)) CUTEst problems...")
flush(stdout)

itmax = Inf
time_limit = 600.0

#=
Benchmark
=#

stats = Dict(name => DataFrame(label=String[],
                                converged=Bool[],
                                iterations=Int[],
                                hvp_evals=Int[],
                                run_time=Float64[],
                                f_seq=AbstractVector[],
                                g_seq=AbstractVector[]) for name in cutest_solvers)

#=
Serial
=#
#=
for i in eachindex(problems)
    println("Starting on problem $i: $(problems[i])...")

    nlp = CUTEstModel(problems[i])

    x0 = nlp.meta.x0
    f(x) = obj(nlp, x)
    fg!(g, x) = objgrad!(nlp, x, g)[1]
    H(x) = hess_op(nlp, x)

    println("Problem dimension: $(size(x0,1))")

    flush(stdout)

    for key in cutest_solvers
        solver_stats = solvers[key](copy(x0), f, fg!, H, itmax=itmax, time_limit=time_limit)

        update_stats!(stats[key], solver_stats, :label, problems[i])
    end

    finalize(nlp)
end
=#
#=
Parallel
=#

broadcast(name -> finalize(CUTEstModel(name)), problems)

addprocs(16; exeflags=["--project", "--heap-size-hint=10G"])

@everywhere using CUTEst, NLPModels
@everywhere include("solvers/solvers.jl")
@everywhere function evalmodel(problem)

    itmax = Inf
    time_limit = 600.0

    nlp = CUTEstModel(problem; decode=false)

    x0 = nlp.meta.x0
    f(x) = obj(nlp, x)
    fg!(g, x) = objgrad!(nlp, x, g)[1]
    H(x) = hess_op(nlp, x)

    d = Dict(name=>SFNStats(typeof(x0[1])) for name in names)

    for key in cutest_solvers
        solver_stats = solvers[key](copy(x0), f, fg!, H, itmax=itmax, time_limit=time_limit, krylov_order=50)

        d[key] = solver_stats
    end

    finalize(nlp)

    return d, problem
end

prob_stats = pmap(evalmodel, problems)

for (d, name) in prob_stats

    for (solver, solver_stats) in d

        update_stats!(stats[solver], solver_stats, :label, name)

    end
end

#=
Save
=#

save_stats(stats, "logs/data/cutest", force=true)