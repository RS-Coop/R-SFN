using LinearAlgebra

using DataFrames
using BenchmarkTools
using Statistics

using QuasiNewton: QuasiNewtonStats, newton!, arc!, rsfn!, update!, elapsed, backtrack!, search_M!, search_η!

#=
Solvers
=#
labels = Dict(:newton => "Newton (Line-search)",

                :arc => "ARC",

                :sfn_fixed => "SFN (Fixed Depth)",
                :sfn_adaptive => "SFN (Adaptive Depth)",

                :rsfn_fixed => "R-SFN (Fixed Depth)",
                :rsfn_adaptive => "R-SFN (Adaptive Depth)",

                :rsfn_M_fixed => "R-SFN M (Fixed Depth)",
                :rsfn_M_adaptive => "R-SFN M (Adaptive Depth)",
            
                :rsfn_meta => "R-SFN (Meta)",)

solvers = Dict(:newton => (args...; kwargs...) -> newton!(args...; posdef=false, kwargs...),

                :arc => (args...; kwargs...) -> arc!(args...; kwargs...),

                :sfn_fixed => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=false, levels=1, kwargs...),
                :sfn_adaptive => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=true, levels=1, kwargs...),

                :rsfn_fixed => (args...; kwargs...) -> rsfn!(args...; M=1e-8, adapt=false, levels=1, kwargs...),
                :rsfn_adaptive => (args...; kwargs...) -> rsfn!(args...; M=1e-8, adapt=true, levels=1, kwargs...),

                :rsfn_M_fixed => (args...; kwargs...) -> rsfn!(args...; M=NaN, adapt=false, levels=1, kwargs...),
                :rsfn_M_adaptive => (args...; kwargs...) -> rsfn!(args...; M=NaN, adapt=true, levels=1, kwargs...))

rosenbrock_solvers = [:newton, :arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive, :rsfn_M_fixed, :rsfn_M_adaptive]
michalewicz_solvers = [:newton, :arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive, :rsfn_M_fixed, :rsfn_M_adaptive]

cutest_solvers = [:arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive, :rsfn_M_fixed, :rsfn_M_adaptive]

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

    return DataFrame(label=String[],
                        dim=Int[],
                        converged=Bool[],
                        iterations=Int[],
                        runtime=Float64[],
                        f_evals=Int[],
                        g_evals=Int[],
                        hvp_evals=Int[],
                        f_seq=Vector{Float64}[],
                        g_seq=Vector{Float64}[],
                        r_seq = Vector{Union{Float64,Missing}}[],
                        λ_seq = Vector{Union{Float64,Missing}}[],
                        k_seq = Vector{Union{Int,Missing}}[],
                        relative_error=Float64[],
                        status=String[])
end