using CUTEst, NLPModels
using SolverBenchmark: save_stats

include("solvers/solvers.jl")

#=
CUTEst problems
=#

# problems = CUTEst.select(max_con=0, only_free_var=true, max_var=1000)
problems = CUTEst.select(contype="unc", max_var=10000)
# problems = ["ROSENBR"]

println("Running $(length(problems)) CUTEst problems...")

itmax = 100

#=
Benchmark
=#

stats = Dict(name => DataFrame(label=String[],
                                converged=Bool[],
                                iterations=Int[],
                                hvp_evals=Int[],
                                run_time=Float64[],
                                f_seq=AbstractVector[],
                                g_seq=AbstractVector[]) for name in names)

for i in eachindex(problems)
    println("Starting on problem $i: $(problems[i])...")

    nlp = CUTEstModel(problems[i])

    x0 = nlp.meta.x0
    f(x) = obj(nlp, x)
    fg!(g, x) = objgrad!(nlp, x, g)[1]
    H(x) = hess_op(nlp, x)

    println("Problem dimension: $(size(x0,1))")

    for (key, solver) in solvers
        solver_stats = solver(copy(x0), f, fg!, H, itmax)

        update_stats!(stats[key], solver_stats, :label, problems[i])
    end

    finalize(nlp)
end

save_stats(stats, "logs/data/cutest", force=true)