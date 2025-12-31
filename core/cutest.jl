using CUTEst, NLPModels
using SolverBenchmark: save_stats
using Distributed
using Statistics: mean

include("solvers.jl")

#=
CUTEst problems
=#

size = "full" #small, medium, large, or full

problems = readlines("core/data/cutest_$size.dat")
# problems = CUTEst.select(contype="unc", max_var=30000)

println("Running $(length(problems)) CUTEst problems...")
flush(stdout)

maximum_or_missing(itr) = isempty(itr) ? missing : mean(itr)
mean_or_missing(itr) = isempty(itr) ? missing : mean(itr)

#=
Benchmark
=#

#=
Serial
=#
#=
max_iter = typemax(Int)-1
max_time = 600.0

stats = Dict(name => DataFrame(label=String[],
                                dim=Int[],
                                converged=Bool[],
                                iterations=Int[],
                                f_evals=Int[],
                                g_evals=Int[],
                                hvp_evals=Int[],
                                runtime=Float64[],
                                f_seq=Vector{Float64}[],
                                g_seq=Vector{Float64}[],
                                r_seq = Vector{Union{Float64,Missing}}[],
                                λ_seq = Vector{Union{Float64,Missing}}[],
                                k_seq = Vector{Union{Int,Missing}}[],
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
    stats_temp = Array{QuasiNewtonStats}(undef, length(cutest_solvers))

    for (k, key) in enumerate(cutest_solvers)
        println(labels[key])
        flush(stdout)

        solver_stats = QuasiNewtonStats{Float64}(true)

        solver_stats = solvers[key](copy(x0), f, fg!, H, max_iter=max_iter, max_time=max_time, history=true)

        solver_min = solver_stats.f_seq[end]

        if solver_min < min
            min = solver_min
        end

        #remove some info
        solver_stats.f_seq = [solver_stats.f_seq[1], solver_min]
        solver_stats.g_seq = [solver_stats.g_seq[1], solver_stats.g_seq[end]]
        solver_stats.r_seq = [maximum_or_missing(solver_stats.r_seq), mean_or_missing(solver_stats.r_seq)]
        solver_stats.λ_seq = [maximum_or_missing(solver_stats.λ_seq), mean_or_missing(solver_stats.λ_seq)]
        solver_stats.k_seq = [maximum_or_missing(solver_stats.k_seq), mean_or_missing(solver_stats.k_seq)]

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
                                g_evals=Int[],
                                hvp_evals=Int[],
                                runtime=Float64[],
                                f_seq=Vector{Float64}[],
                                g_seq=Vector{Float64}[],
                                r_seq = Vector{Union{Float64,Missing}}[],
                                λ_seq = Vector{Union{Float64,Missing}}[],
                                k_seq = Vector{Union{Int,Missing}}[],
                                relative_error=Float64[],
                                status=String[]) for name in cutest_solvers)

# broadcast(name -> finalize(CUTEstModel(name)), problems)

addprocs(128; exeflags=["--project", "--heap-size-hint=4G"])

@everywhere begin
    using LinearAlgebra
    BLAS.set_num_threads(1)
end

@everywhere using CUTEst, NLPModels
@everywhere include("solvers.jl")
@everywhere function evalmodel(problem)

    max_iter = typemax(Int)-1
    max_time = 3600.0

    nlp = CUTEstModel(problem; decode=false)

    x0 = nlp.meta.x0
    f = x -> obj(nlp, x)
    fg! = (g, x) -> objgrad!(nlp, x, g)[1]
    H = x -> hess_op(nlp, x)

    d = Dict(name=>QuasiNewtonStats{typeof(x0[1])}(true) for name in cutest_solvers)

    min = Inf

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

        if solver_min < min
            min = solver_min
        end

        #remove some info
        solver_stats.f_seq = [solver_stats.f_seq[1], solver_min]
        solver_stats.g_seq = [solver_stats.g_seq[1], solver_stats.g_seq[end]]
        solver_stats.r_seq = [maximum_or_missing(solver_stats.r_seq), mean_or_missing(solver_stats.r_seq)]
        solver_stats.λ_seq = [maximum_or_missing(solver_stats.λ_seq), mean_or_missing(solver_stats.λ_seq)]
        solver_stats.k_seq = [maximum_or_missing(solver_stats.k_seq), mean_or_missing(solver_stats.k_seq)]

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

save_stats(stats, "logs/data/cutest_$size", force=true)