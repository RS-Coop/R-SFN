using LinearAlgebra

using DataFrames
using BenchmarkTools
using Statistics

using QuasiNewton: QuasiNewtonStats, minimize!, newton!, arc!, rsfn!, update!, elapsed, backtrack!, EigenSolver, BlockLFASolver

#=
Solvers
=#
labels = Dict(:newton => "Newton (Backtracking LS)",

                :arc => "ARC",

                :sfn => "SFN",
                :rsfn => "R-SFN",
                :rsfn_0 => "R-SFN (Small M₀)",
                :rsfn_eigen => "R-SFN (Eigen)",

                :rsfn_meta => "R-SFN (Meta)",
                
                :sfn_backtrack => "SFN (Backtracking LS)",
                :rsfn_backtrack => "R-SFN (Backtracking LS)",

                :rsfn_lfa_perturbed => "R-SFN (LFA, Perturbed)",
                :rsfn_eigen_perturbed => "R-SFN (Eigen, Perturbed)",
                
                :rsfn_single => "R-SFN (b=1)",
                :rsfn_double => "R-SFN (b=1, 2m)",
                :rsfn_block_random => "R-SFN (b=2, Random)",
                :rsfn_block_ritz => "R-SFN (b=2, Ritz)")

solvers = Dict(:newton => (args...; kwargs...) -> newton!(args...; posdef=false, kwargs...),

                :arc => (args...; kwargs...) -> arc!(args...; kwargs...),

                :sfn => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=true, levels=1, kwargs...),
                :rsfn => (args...; kwargs...) -> rsfn!(args...; M=NaN, adapt=true, α=0.25, levels=1, kwargs...),
                :rsfn_0 => (args...; kwargs...) -> rsfn!(args...; M=1e-6, adapt=true, α=0.25, levels=1, kwargs...),
                :rsfn_eigen => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, perturbation=false, M=NaN, α=0.25, kwargs...),
                
                :sfn_backtrack => (args...; kwargs...) -> rsfn!(args...; linesearch=backtrack!, M=0., adapt=true, levels=1, kwargs...),
                :rsfn_backtrack => (args...; kwargs...) -> rsfn!(args...; linesearch=backtrack!, M=NaN, adapt=true, levels=1, kwargs...),
                
                :rsfn_lfa_perturbed => (args...; kwargs...) -> rsfn!(args...; perturbation=true, M=NaN, adapt=true, α=0.25, levels=1, kwargs...),
                :rsfn_eigen_perturbed => (args...; kwargs...) -> rsfn!(args...; solver=EigenSolver, perturbation=true, M=NaN, α=0.25, kwargs...),
                
                :rsfn_single => (x0, args...; kwargs...) -> rsfn!(x0, args...; solver=BlockLFASolver, M=NaN, enrichment=false, α=0.25, block_size=1, depth=ceil(Int, log2(length(x0))), kwargs...),
                :rsfn_double => (x0, args...; kwargs...) -> rsfn!(x0, args...; solver=BlockLFASolver, M=NaN, enrichment=false, α=0.25, block_size=1, depth=2*ceil(Int, log2(length(x0))), kwargs...),
                :rsfn_block_random => (x0, args...; kwargs...) -> rsfn!(x0, args...; solver=BlockLFASolver, M=NaN, enrichment=false, α=0.25, block_size=2, depth=ceil(Int, log2(length(x0))), kwargs...),
                :rsfn_block_ritz => (x0, args...; kwargs...) -> rsfn!(x0, args...; solver=BlockLFASolver, M=NaN, enrichment=true, α=0.25, block_size=2, depth=ceil(Int, log2(length(x0))), kwargs...))

rosenwicz_solvers = [:newton, :arc, :rsfn_backtrack, :sfn_backtrack]
cutest_full_solvers = [:arc, :rsfn, :rsfn_0, :rsfn_lfa_perturbed]
cutest_small_solvers = [:rsfn_eigen, :rsfn_eigen_perturbed]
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
                        f_seq = Vector{Float64}[],
                        g_seq = Vector{Float64}[],
                        r_seq = Vector{Union{Float64,Missing}}[],
                        λ_seq = Vector{Union{Float64,Missing}}[],
                        k_seq = Vector{Union{Int,Missing}}[],
                        relative_error = Float64[],
                        status = String[])
end