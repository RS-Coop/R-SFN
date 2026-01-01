using Distributed
using CUTEst, NLPModels
using SolverBenchmark: save_stats

using QuasiNewton: QuasiNewtonStats

include("solvers.jl")

#=
CUTEst problems
=#
size = "full" #small, medium, large, or full
mode = :serial #serial or parallel

problems = readlines("core/data/cutest_$size.dat")

println("Running $(length(problems)) CUTEst problems...")
println("Using $(cutest_solvers)")
flush(stdout)

stats = Dict(name => make_df() for name in cutest_solvers)

max_iter = typemax(Int)-1
max_time = 3600

#=
Serial
=#
if mode == :serial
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

        min_val = Inf
        stats_temp = Array{QuasiNewtonStats{Float64}}(undef, length(cutest_solvers))

        for (k, key) in enumerate(cutest_solvers)
            println(labels[key])
            flush(stdout)

            solver_stats = solvers[key](copy(x0), f, fg!, H, max_iter=max_iter, max_time=max_time, history=true)

            solver_min = solver_stats.f_seq[end]

            if solver_min < min_val
                min_val = solver_min
            end

            #remove some info
            solver_stats.f_seq = [solver_stats.f_seq[1], solver_min]
            solver_stats.g_seq = [solver_stats.g_seq[1], solver_stats.g_seq[end]]
            solver_stats.r_seq = [maximum_or_missing(solver_stats.r_seq), mean_or_missing(solver_stats.r_seq)]
            solver_stats.λ_seq = [maximum_or_missing(solver_stats.λ_seq), mean_or_missing(solver_stats.λ_seq)]
            solver_stats.k_seq = [maximum_or_missing(solver_stats.k_seq), let v = mean_or_missing(solver_stats.k_seq); ismissing(v) ? missing : ceil(Int, v) end]

            stats_temp[k] = solver_stats
        end

        for (k, key) in enumerate(cutest_solvers)
            solver_min = stats_temp[k].f_seq[end]

            re = abs(solver_min-min_val)/min_val

            update_stats!(stats[key], stats_temp[k], (:label, problems[i]), (:relative_error, re), (:dim, dim))
        end

        finalize(nlp)
    end
#=
Parallel
=#
elseif mode == :parallel

    @everywhere begin
        using LinearAlgebra
        BLAS.set_num_threads(1)
    end

    @everywhere using CUTEst, NLPModels
    @everywhere include("solvers.jl")
    @everywhere function evalmodel(problem)

        nlp = CUTEstModel(problem; decode=false)

        x0 = nlp.meta.x0
        f = x -> obj(nlp, x)
        fg! = (g, x) -> objgrad!(nlp, x, g)[1]
        H = x -> hess_op(nlp, x)

        d = Dict{Symbol, QuasiNewtonStats{typeof(x0[1])}}()

        min_val = Inf

        for key in cutest_solvers
            solver_stats = QuasiNewtonStats{typeof(x0[1])}(true)

            try
                solver_stats = solvers[key](copy(x0), f, fg!, H; max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
            catch e
                push!(solver_stats.f_seq, f(x0))
                push!(solver_stats.g_seq, Inf)
                solver_stats.status = sprint(showerror, e)
            end

            solver_min = solver_stats.f_seq[end]

            if solver_min < min_val
                min_val = solver_min
            end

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

    prob_stats = pmap(evalmodel, problems; batch_size=1)

    for (d, name, min_val, dim) in prob_stats

        for (solver, solver_stats) in d

            solver_min = solver_stats.f_seq[end]
            re = abs(solver_min-min_val)/min_val

            update_stats!(stats[solver], solver_stats, (:label, name), (:relative_error, re), (:dim, dim))

        end
    end
end

save_stats(stats, "logs/data/cutest_$size", force=true)