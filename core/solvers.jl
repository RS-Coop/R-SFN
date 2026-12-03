using LinearAlgebra

using DataFrames
using StatsBase

using QuasiNewton: ARC, Newton, Objective, QuasiNewtonStats, RSFN, minimize!, newton!, arc!, rsfn!, update!, elapsed, EigenSolver, backtrack_armijo

#=
Solvers
=#

labels = Dict(:newton => "Newton",

                :arc => "ARC",

                :sfn => "SFN",

                :rsfn => "R-SFN-LFA",
                :rsfn_nopert => "R-SFN-LFA (no eigenstep)",
                :rsfn_ceil => "RSFN-LFA (fixed max depth)",
                :rsfn_noadapt => "RSFN-LFA (no adaptation)",

                :rsfn_eigen => "R-SFN-Eigen",
                :rsfn_eigen_nopert => "R-SFN-Eigen (no eigenstep)")

solvers = Dict(:newton => (args...; kwargs...) -> newton!(args...; kwargs...),

                :arc => (args...; kwargs...) -> arc!(args...; kwargs...),

                :sfn => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=true, linesearch=backtrack_armijo, kwargs...),

                :rsfn => (args...; kwargs...) -> rsfn!(args...; M=nothing, M₊=1e1, M₋=0.25, adapt=true, eigenstep=true, kwargs...),
                :rsfn_nopert => (args...; kwargs...) -> rsfn!(args...; M=nothing, M₊=1e1, M₋=0.25, adapt=true, eigenstep=false, kwargs...),
                :rsfn_ceil => (x, args...; kwargs...) -> rsfn!(x, args...; M=nothing, M₊=1e1, M₋=0.25, adapt=true, eigenstep=true, max_depth=min(length(x), 1000), kwargs...),
                :rsfn_noadapt => (x, args...; kwargs...) -> rsfn!(x, args...; M=nothing, M₊=1e1, M₋=0.25, adapt=false, eigenstep=true, depth=ceil(Int, sqrt(length(x))), kwargs...),

                :rsfn_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, M=nothing, M₊=1e1, M₋=0.25, eigenstep=true, kwargs...),
                :rsfn_eigen_nopert => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, M=nothing, M₊=1e1, M₋=0.25, eigenstep=false, kwargs...))

rosenwicz_solvers = [:arc, :rsfn, :sfn, :newton]
cutest_full_solvers = [:arc, :rsfn, :rsfn_nopert, :rsfn_ceil, :rsfn_noadapt, :sfn]
cutest_small_solvers = [:arc, :rsfn_eigen, :rsfn_eigen_nopert]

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
                        function_evals = Int[],
                        gradient_evals = Int[],
                        hessian_evals = Int[],
                        function_values = Vector{Union{Float64,Missing}}[],
                        gradient_norms = Vector{Union{Float64,Missing}}[],
                        regularization_values = Vector{Union{Float64,Missing}}[],
                        krylov_iterations = Vector{Union{Int,Missing}}[],
                        residual_norms = Vector{Union{Float64,Missing}}[],
                        error = Float64[],
                        status = String[])
end
