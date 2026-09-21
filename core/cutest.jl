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

    function make_model(prob)
        nlp = CUTEstModel(prob; decode=false)
        x0 = nlp.meta.x0
        f(x) = obj(nlp, x)
        fg!(g, x) = objgrad!(nlp, x, g)[1]
        H(x) = hess_op(nlp, x)
        return nlp, x0, f, fg!, H
    end
end

problems = readlines("core/data/cutest_$SIZE.dat")

println("Running $(length(problems)) CUTEst problems...")
println("Using $(cutest_solvers)")
flush(stdout)

stats = Dict(name => make_df() for name in cutest_solvers)

# Parallel evaluation
@everywhere function evalmodel(problem)
    d = Dict{Symbol, QuasiNewtonStats{Float64}}()

    min_val = Inf
    dim = 0

    # Warmup
    # println("Warming up for $problem...")
    @info "Warming up" worker=myid() problem=problem
    for key in cutest_solvers
        nlp, x0, f, fg!, H = make_model(problem)
        dim = length(x0)
        try
            solvers[key](copy(x0), f, fg!, H; max_iter=5, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
        finally
            finalize(nlp)
        end
    end

    # Benchmark
    for key in cutest_solvers
        # println("Running $key on $problem...")
        @info "Starting solver" worker=myid() solver=key problem=problem

        solver_stats = QuasiNewtonStats{Float64}(true)
        nlp, x0, f, fg!, H = make_model(problem)
        try
            solver_stats = solvers[key](copy(x0), f, fg!, H; max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
        catch e
            push!(solver_stats.f_seq, missing)
            push!(solver_stats.g_seq, missing)
            solver_stats.status = sprint(showerror, e)
        finally
            finalize(nlp)
        end

        # println("Finished $key on $problem")
        @info "Finished solver" worker=myid() solver=key problem=problem

        solver_min = solver_stats.f_seq[end]
        if !ismissing(solver_min)
            min_val = min(min_val, solver_min)
        end

        #remove some info
        solver_stats.f_seq = [solver_stats.f_seq[1], solver_min]
        solver_stats.g_seq = [solver_stats.g_seq[1], solver_stats.g_seq[end]]
        solver_stats.r_seq = [maximum_or_missing(solver_stats.r_seq), mean_or_missing(solver_stats.r_seq)]
        solver_stats.M_seq = [maximum_or_missing(solver_stats.M_seq), mean_or_missing(solver_stats.M_seq)]
        solver_stats.k_seq = [maximum_or_missing(solver_stats.k_seq), let v = mean_or_missing(solver_stats.k_seq); ismissing(v) ? missing : ceil(Int, v) end]

        d[key] = solver_stats
    end

    return d, problem, min_val, dim
end

# Execute in parallel
prob_stats = pmap(evalmodel, problems; batch_size=1)

# Update stats
for (d, name, min_val, dim) in prob_stats

    for (solver, solver_stats) in d

        solver_min = solver_stats.f_seq[end]
        error = abs(solver_min-min_val)

        update_stats!(stats[solver], solver_stats, (:label, name), (:error, error), (:dim, dim))

    end
end

# Save stats
save_stats(stats, "logs/data/cutest_$(SIZE)", force=true)
