using LinearAlgebra

using DataFrames
using StatsBase

using QuasiNewton: NewtonOptimizer, Objective, QuasiNewtonStats, minimize!, newton!, arc!, rsfn!, update!, elapsed, EigenSolver, backtrack_armijo

#=
Solvers
=#

labels = Dict(:newton => "Newton",

                :arc => "ARC",

                :sfn => "SFN",

                :rsfn => "R-SFN-LFA",
                :rsfn_0 => "R-SFN-LFA (Fixed M)",
                :rsfn_nopert => "R-SFN-LFA (No Eigenstep)",
                :rsfn_ceil => "RSFN-LFA (Fixed max depth)",
                :rsfn_noadapt => "RSFN-LFA (No adaptation)",

                :rsfn_eigen => "R-SFN-Eigen",
                :rsfn_0_eigen => "R-SFN-Eigen (Fixed M)",
                :rsfn_eigen_nopert => "R-SFN-Eigen (No Eigenstep)",

                :rsfn_meta => "R-SFN (Meta)")

solvers = Dict(:newton => (args...; kwargs...) -> newton!(args...; posdef=false, kwargs...),

                :arc => (args...; kwargs...) -> arc!(args...; kwargs...),

                :sfn => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=true, linesearch=backtrack_armijo, kwargs...),

                :rsfn => (args...; kwargs...) -> rsfn!(args...; M=NaN, M₊=1e1, M₋=0.25, adapt=true, eigenstep=true, kwargs...),
                :rsfn_0 => (args...; kwargs...) -> rsfn!(args...; M=1e0, M₊=1e1, M₋=0.25, adapt=true, eigenstep=true, kwargs...),
                :rsfn_nopert => (args...; kwargs...) -> rsfn!(args...; M=NaN, M₊=1e1, M₋=0.25, adapt=true, eigenstep=false, kwargs...),
                :rsfn_ceil => (x, args...; kwargs...) -> rsfn!(x, args...; M=NaN, M₊=1e1, M₋=0.25, adapt=true, eigenstep=true, max_depth=min(length(x), 1000), kwargs...),
                :rsfn_noadapt => (x, args...; kwargs...) -> rsfn!(x, args...; M=NaN, M₊=1e1, M₋=0.25, adapt=false, eigenstep=true, depth=ceil(Int, sqrt(length(x))), kwargs...),

                :rsfn_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, M=NaN, M₊=1e1, M₋=0.25, eigenstep=true, kwargs...),
                :rsfn_0_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, M=1e0, M₊=1e1, M₋=0.25, eigenstep=true, kwargs...),
                :rsfn_eigen_nopert => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, M=NaN, M₊=1e1, M₋=0.25, eigenstep=false, kwargs...),)

rosenwicz_solvers = [:arc, :rsfn, :sfn, :newton]
cutest_full_solvers = [:arc, :rsfn, :rsfn_0, :rsfn_nopert, :rsfn_ceil, :rsfn_noadapt, :sfn]
cutest_small_solvers = [:arc, :rsfn_eigen, :rsfn_0_eigen, :rsfn_eigen_nopert]

#=
Stats
=#

maximum_or_missing(itr) = isempty(itr) ? missing : maximum(itr)
mean_or_missing(itr) = isempty(itr) ? missing : mean(itr)

function update_stats!(stats::DataFrame, s::QuasiNewtonStats, extras::Tuple{Symbol, Union{String, Int64, Float64}}...)
    d = Dict(key=>getfield(s, key) for key in fieldnames(typeof(s)) if key != :history)

    for extra in extras
        d[extra[1]] = extra[2]
    end

    push!(stats, d)
end

function make_df()

    return DataFrame(label = String[],
                        dim = Int[],
                        converged = Bool[],
                        iterations = Int[],
                        runtime = Float64[],
                        f_evals = Int[],
                        g_evals = Int[],
                        hvp_evals = Int[],
                        f_seq = Vector{Union{Float64,Missing}}[],
                        g_seq = Vector{Union{Float64,Missing}}[],
                        r_seq = Vector{Union{Float64,Missing}}[],
                        M_seq = Vector{Union{Float64,Missing}}[],
                        k_seq = Vector{Union{Int,Missing}}[],
                        error = Float64[],
                        status = String[])
end
