using LinearAlgebra

using DataFrames
using BenchmarkTools
using Statistics

using QuasiNewton: QuasiNewtonStats, minimize!, newton!, arc!, rsfn!, update!, elapsed, EigenSolver, BlockLFASolver, search_M!, search_η!, armijo!

#=
Solvers
=#
labels = Dict(:newton => "Newton (Backtracking LS)",

                :arc => "ARC",

                :sfn => "SFN",

                :rsfn => "R-SFN (LFA)",
                :rsfn_0 => "R-SFN (Small M₀)",
                :rsfn_M => "R-SFN (M Search)",

                :rsfn_eigen => "R-SFN (Eigen)",
                :rsfn_eigen_nostep => "R-SFN (Eigen, Simple)",
                :rsfn_M_eigen => "R-SFN (Eigen)",
                :rsfn_M_eigen_nostep => "R-SFN (Eigen, Simple)",
                
                :rsfn_meta => "R-SFN (Meta)")

solvers = Dict(:newton => (args...; kwargs...) -> newton!(args...; posdef=false, kwargs...),

                :arc => (args...; kwargs...) -> arc!(args...; kwargs...),

                :sfn => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=true, kwargs...),

                :rsfn => (args...; kwargs...) -> rsfn!(args...; linesearch=search_η!, M=NaN, M₊=2.0, M₋=0.25, adapt=true, eigenstep=true, kwargs...),
                :rsfn_0 => (args...; kwargs...) -> rsfn!(args...; linesearch=search_η!, M=1e0, M₊=2.0, M₋=0.25, adapt=true, eigenstep=true, kwargs...),
                :rsfn_M => (args...; kwargs...) -> rsfn!(args...;  linesearch=search_M!, M=NaN, M₊=2.0, M₋=0.25, adapt=true, eigenstep=true, kwargs...),
                :rsfn_M0 => (args...; kwargs...) -> rsfn!(args...;  linesearch=search_M!, M=1e0, M₊=2.0, M₋=0.25, adapt=true, eigenstep=true, kwargs...),

                :rsfn_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, M=1e0, eigenstep=true, kwargs...),
                :rsfn_eigen_nostep => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, M=1e0, eigenstep=false, kwargs...),

                :rsfn_M_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, linesearch=search_M!, M=1e0, eigenstep=true, kwargs...),
                :rsfn_M_eigen_nostep => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, linesearch=search_M!, M=1e0, eigenstep=false, kwargs...))

rosenwicz_solvers = [:newton, :arc, :rsfn, :sfn]
cutest_full_solvers = [:arc, :rsfn, :rsfn_0, :rsfn_M, :rsfn_M0]
cutest_small_solvers = [:rsfn_eigen, :rsfn_eigen_nostep, :rsfn_M_eigen, :rsfn_M_eigen_nostep]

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
                        relative_error = Float64[],
                        status = String[])
end