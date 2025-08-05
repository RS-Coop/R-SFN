using BenchmarkTools
using Statistics
using LinearAlgebra
using DataFrames
using QuasiNewton: newton!, arc!, rsfn!, Stats, update!, elapsed

function update_stats!(stats::DataFrame, s::Stats, extras::Tuple{Symbol, Union{String, Int64, Float64}}...)
    d = Dict(key=>getfield(s, key) for key in fieldnames(typeof(s)))
    
    for extra in extras
        d[extra[1]] = extra[2]
    end

    push!(stats, d)
end

# include("gd.jl")

#=
Solvers
=#

names = [:gd, :newton, :arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive]

labels = Dict(:gd => "Gradient Descent (Line-search)",
                :newton => "Newton (Line-search)",
                :arc => "ARC",
                :sfn_fixed => "SFN (Fixed Rank)",
                :sfn_adaptive => "SFN (Adaptive Rank)",
                :rsfn_fixed => "R-SFN (Fixed Rank)",
                :rsfn_adaptive => "R-SFN (Adaptive Rank)",
                :rsfn_M_fixed => "R-SFN M (Fixed Rank)",
                :rsfn_M_adaptive => "R-SFN M (Adaptive Rank)",
                :rsfn_meta => "R-SFN (Meta)")

solvers = Dict(:newton => (args...;kwargs...) -> newton!(args...; linesearch=true, posdef=false, kwargs...),
                :arc => (args...;kwargs...) -> arc!(args...; kwargs...),
                :sfn_fixed => (args...;kwargs...) -> rsfn!(args...; mode=:LFASolver, M=0., linesearch=true, adapt=false, depth=1, kwargs...),
                :sfn_adaptive => (args...;kwargs...) -> rsfn!(args...; mode=:LFASolver, M=0., linesearch=true, adapt=true, depth=10, kwargs...),
                :rsfn_fixed => (args...;kwargs...) -> rsfn!(args...; mode=:LFASolver, M=1e-8, linesearch=true, adapt=false, depth=1, kwargs...),
                :rsfn_adaptive => (args...;kwargs...) -> rsfn!(args...; mode=:LFASolver, M=1e-8,  linesearch=true, adapt=true, depth=10, kwargs...),
                :rsfn_M_fixed => (args...;kwargs...) -> rsfn!(args...; mode=:LFASolver, M=NaN, linesearch=true, adapt=false, depth=1, kwargs...),
                :rsfn_M_adaptive => (args...;kwargs...) -> rsfn!(args...; mode=:LFASolver, M=NaN, linesearch=true, adapt=true, depth=10, kwargs...))
                # :gd_ls => (args...;kwargs...) -> gd!(args...;kwargs..., linesearch=true)

rosenbrock_solvers = [:newton, :arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive]
michalewicz_solvers = [:newton, :arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive]
cutest_solvers = [:arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive, :rsfn_M_fixed, :rsfn_M_adaptive]