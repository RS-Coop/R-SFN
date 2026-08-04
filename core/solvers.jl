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
                
                :rsfn_meta => "R-SFN (Meta)",
                
                :sfn_backtrack => "SFN (Backtracking LS)",
                :rsfn_backtrack => "R-SFN (Backtracking LS)",
                
                :rsfn_single => "R-SFN (b=1)",
                :rsfn_double => "R-SFN (b=1, 2m)",
                :rsfn_block_random => "R-SFN (b=2, Random)",
                :rsfn_block_ritz => "R-SFN (b=2, Ritz)")

solvers = Dict(:newton => (args...; kwargs...) -> newton!(args...; posdef=false, kwargs...),

                :arc => (args...; kwargs...) -> arc!(args...; kwargs...),

                :sfn => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=true, kwargs...),

                :rsfn => (args...; kwargs...) -> rsfn!(args...; M=NaN, adapt=true, eigenstep=true, kwargs...),
                :rsfn_0 => (args...; kwargs...) -> rsfn!(args...; M=1e-6, adapt=true, eigenstep=true, kwargs...),
                :rsfn_M => (args...; kwargs...) -> rsfn!(args...; M=1e0, adapt=true, eigenstep=true, linesearch=search_M!, kwargs...),
                :rsfn_armijo => (args...; kwargs...) -> rsfn!(args...; M=NaN, adapt=true, eigenstep=true, linesearch=armijo!, kwargs...),

                :rsfn_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, eigenstep=true, M=NaN, kwargs...),
                :rsfn_eigen_nostep => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, eigenstep=false, M=NaN, kwargs...),
                
                :rsfn_single => (x0, args...; kwargs...) -> rsfn!(x0, args...; solver=BlockLFASolver, M=NaN, enrichment=false, block_size=1, depth=ceil(Int, log2(length(x0))), kwargs...),
                :rsfn_double => (x0, args...; kwargs...) -> rsfn!(x0, args...; solver=BlockLFASolver, M=NaN, enrichment=false, block_size=1, depth=2*ceil(Int, log2(length(x0))), kwargs...),
                :rsfn_block_random => (x0, args...; kwargs...) -> rsfn!(x0, args...; solver=BlockLFASolver, M=NaN, enrichment=false, block_size=2, depth=ceil(Int, log2(length(x0))), kwargs...),
                :rsfn_block_ritz => (x0, args...; kwargs...) -> rsfn!(x0, args...; solver=BlockLFASolver, M=NaN, enrichment=true, block_size=2, depth=ceil(Int, log2(length(x0))), kwargs...))

rosenwicz_solvers = [:newton, :arc, :rsfn, :sfn]
cutest_full_solvers = [:arc, :rsfn, :rsfn_0, :rsfn_M]
cutest_small_solvers = [:rsfn_eigen, :rsfn_eigen_nostep]
cutest_block_solvers = [:rsfn_single, :rsfn_double, :rsfn_block_random, :rsfn_block_prev]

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
                        λ_seq = Vector{Union{Float64,Missing}}[],
                        k_seq = Vector{Union{Int,Missing}}[],
                        relative_error = Float64[],
                        status = String[])
end