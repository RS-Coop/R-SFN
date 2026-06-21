using Distributed
using SolverBenchmark: save_stats

# CUTEst problems

@everywhere begin
    using CUTEst, NLPModels
    using LinearAlgebra
    using Random

    const SIZE = "full" #small, medium, large, or full

    const GLOBAL_SEED = UInt(71757)

    Random.seed!(GLOBAL_SEED)

    BLAS.set_num_threads(1)

    include("solvers.jl")

    const max_iter = typemax(Int) - 1
    const max_time = 600 #3600

    if SIZE == "small"
        const cutest_solvers = cutest_small_solvers
    else
        const cutest_solvers = cutest_full_solvers
    end
end

problems = readlines("core/data/cutest_$SIZE.dat")

println("Running $(length(problems)) CUTEst problems...")
println("Using $(cutest_solvers)")
flush(stdout)

stats = Dict(name => make_df() for name in cutest_solvers)

# Parallel evaluation
@everywhere function evalmodel(problem)
    nlp = CUTEstModel(problem; decode=false)

    x0 = nlp.meta.x0
    f = x -> obj(nlp, x)
    fg! = (g, x) -> objgrad!(nlp, x, g)[1]
    H = x -> hess_op(nlp, x)

    d = Dict{Symbol, QuasiNewtonStats{typeof(x0[1])}}()

    min_val = Inf

    rng = Random.Xoshiro(hash(problem, GLOBAL_SEED))

    for key in shuffle(rng, cutest_solvers)
        solver_stats = QuasiNewtonStats{typeof(x0[1])}(true)

        try
            solvers[key](copy(x0), f, fg!, H; max_iter=5, max_time=1e1, atol=1e-5, rtol=1e-6, history=true)
            solver_stats = solvers[key](copy(x0), f, fg!, H; max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
        catch e
            push!(solver_stats.f_seq, f(x0))
            push!(solver_stats.g_seq, Inf)
            solver_stats.status = sprint(showerror, e)
        end

        solver_min = solver_stats.f_seq[end]

        min_val = min(min_val, solver_min)

        #remove some info
        solver_stats.f_seq = [solver_stats.f_seq[1], solver_min]
        solver_stats.g_seq = [solver_stats.g_seq[1], solver_stats.g_seq[end]]
        solver_stats.r_seq = [maximum_or_missing(solver_stats.r_seq), mean_or_missing(solver_stats.r_seq)]
        solver_stats.λ_seq = [maximum_or_missing(solver_stats.λ_seq), mean_or_missing(solver_stats.λ_seq)]
        solver_stats.k_seq = [maximum_or_missing(solver_stats.k_seq), let v = mean_or_missing(solver_stats.k_seq); ismissing(v) ? missing : ceil(Int, v) end]

        d[key] = solver_stats
    end

    finalize(nlp)

    return d, problem, min_val, length(x0)
end

# Execute in parallel
prob_stats = pmap(evalmodel, problems; batch_size=8)

# Update stats
for (d, name, min_val, dim) in prob_stats

    for (solver, solver_stats) in d

        solver_min = solver_stats.f_seq[end]
        re = abs(solver_min-min_val)/min_val

        update_stats!(stats[solver], solver_stats, (:label, name), (:relative_error, re), (:dim, dim))

    end
end

# Save stats
save_stats(stats, "logs/data/cutest_$(SIZE)", force=true)
