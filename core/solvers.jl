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

                :rsfn => "R-SFN-LFA (Est. M, Step search)",
                :rsfn_0 => "R-SFN-LFA (Fixed M, Step search)",
                :rsfn_M => "R-SFN-LFA (Est. M, Reg. search)",
                :rsfn_M0 => "R-SFN-LFA (M Search, Reg. search)",

                :rsfn_eigen => "R-SFN-Eigen (Est. M, Step search)",
                :rsfn_0_eigen => "R-SFN-Eigen (Fixed M, Step search)",
                :rsfn_M_eigen => "R-SFN-Eigen (Est. M, Reg. search)",
                :rsfn_M0_eigen => "R-SFN-Eigen (M Search, Reg. search)",
                
                :rsfn_meta => "R-SFN (Meta, Step search)",
                :rsfn_M_meta => "R-SFN (Meta, Reg. search)")

solvers = Dict(:newton => (args...; kwargs...) -> newton!(args...; posdef=false, kwargs...),

                :arc => (args...; kwargs...) -> arc!(args...; kwargs...),

                :sfn => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=true, kwargs...),

                :rsfn => (args...; kwargs...) -> rsfn!(args...; linesearch=search_η!, M=NaN, M₊=2.0, M₋=0.25, adapt=true, eigenstep=true, kwargs...),
                :rsfn_0 => (args...; kwargs...) -> rsfn!(args...; linesearch=search_η!, M=1e0, M₊=2.0, M₋=0.25, adapt=true, eigenstep=true, kwargs...),
                :rsfn_M => (args...; kwargs...) -> rsfn!(args...; linesearch=search_M!, M=NaN, M₊=2.0, M₋=0.25, adapt=true, eigenstep=true, kwargs...),
                :rsfn_M0 => (args...; kwargs...) -> rsfn!(args...; linesearch=search_M!, M=1e0, M₊=2.0, M₋=0.25, adapt=true, eigenstep=true, kwargs...),

                :rsfn_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, linesearch=search_η!, M=NaN, M₊=2.0, M₋=0.25, eigenstep=true, kwargs...),
                :rsfn_0_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, linesearch=search_η!, M=1e0, M₊=2.0, M₋=0.25, eigenstep=true, kwargs...),
                :rsfn_M_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, linesearch=search_M!, M=NaN, M₊=2.0, M₋=0.25, eigenstep=true, kwargs...),
                :rsfn_M0_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, linesearch=search_M!, M=1e0, M₊=2.0, M₋=0.25, eigenstep=true, kwargs...))

rosenwicz_solvers = [:newton, :arc, :rsfn, :sfn]
cutest_full_solvers = [:arc, :rsfn, :rsfn_0, :rsfn_M, :rsfn_M0]
cutest_small_solvers = [:rsfn_eigen, :rsfn_0_eigen, :rsfn_M_eigen, :rsfn_M0_eigen]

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