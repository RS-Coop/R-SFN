using Distributed
using SolverBenchmark: save_stats

###############################################################################

# CUTEst problem setup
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
        x = nlp.meta.x0
        return nlp, x
    end
end

problems = readlines("core/data/cutest_$SIZE.dat")

println("Running $(length(problems)) CUTEst problems...")
println("Using $(cutest_solvers)")

stats = Dict(name => make_df() for name in cutest_solvers)

# Parallel evaluation
@everywhere function evalmodel(problem)
    d = Dict{Symbol, QuasiNewtonStats{Float64}}()

    min_val = Inf
    dim = 0

    # Warmup
    @info "Warming up" worker=myid() problem=problem
    for key in cutest_solvers
        nlp, x = make_model(problem)
        dim = length(x)
        try
            solvers[key](copy(x), nlp; max_iter=max_iter, max_time=10, atol=1e-5, rtol=1e-6, history=true)
        catch e
            @warn "Warmup failed" worker=myid() solver=key problem=problem exception=(e, catch_backtrace())
        finally
            finalize(nlp)
        end
    end

    # Benchmark
    for key in cutest_solvers
        @info "Starting solver" worker=myid() solver=key problem=problem
        solver_stats = QuasiNewtonStats{Float64}(true)
        nlp, x = make_model(problem)
        try
            solver_stats = solvers[key](copy(x), nlp; max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
        catch e
            push!(solver_stats.function_values, NaN)
            push!(solver_stats.gradient_norms, NaN)
            solver_stats.status = sprint(showerror, e)
        finally
            finalize(nlp)
        end

        @info "Finished solver" worker=myid() solver=key problem=problem

        solver_min = solver_stats.function_values[end]
        if !ismissing(solver_min) && !isnan(solver_min)
            min_val = min(min_val, solver_min)
        end

        #remove some info
        # solver_stats.function_values = [solver_stats.function_values[1], solver_min]
        # solver_stats.gradient_norms = [solver_stats.gradient_norms[1], solver_stats.gradient_norms[end]]
        if !isempty(solver_stats.regularization_values)
            solver_stats.regularization_values = [maximum(solver_stats.regularization_values), mean(solver_stats.regularization_values)]
        end
        if !isempty(solver_stats.krylov_iterations)
            solver_stats.krylov_iterations = [maximum(solver_stats.krylov_iterations), ceil(Int, mean(solver_stats.krylov_iterations))]
        end
        if !isempty(solver_stats.residual_norms)
            solver_stats.residual_norms = [maximum(solver_stats.residual_norms), mean(solver_stats.residual_norms)]
        end

        d[key] = solver_stats
    end

    return d, problem, min_val, dim
end

# Execute in parallel
prob_stats = pmap(evalmodel, problems; batch_size=1)

# Update stats
for (d, name, min_val, dim) in prob_stats

    for (solver, solver_stats) in d

        # solver_min = solver_stats.function_values[end]
        # error = abs(solver_min - min_val) / max(abs(min_val), 1)

        update_stats!(stats[solver], solver_stats, (:label, name), (:minimum, min_val), (:dim, dim))

    end
end

# Save stats
save_stats(stats, "logs/data/cutest_$(SIZE)", force=true)
