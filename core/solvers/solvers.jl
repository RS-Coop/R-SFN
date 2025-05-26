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

names = [:gd, :newton, :arc, :sfn, :rsfn_fixed, :rsfn_adaptive]

labels = Dict(:gd => "Gradient Descent (Line-search)",
                :newton => "Newton (Line-search)",
                :arc => "ARC",
                :sfn => "SFN (λ=0)",
                :rsfn_fixed => "R-SFN (Fixed Rank)",
                :rsfn_adaptive => "R-SFN (Adaptive Rank)")

solvers = Dict(:newton => (args...;kwargs...) -> newton!(args...; linesearch=true, posdef=false, kwargs...),
                :arc => (args...;kwargs...) -> arc!(args...; kwargs...),
                :sfn => (args...;kwargs...) -> rsfn!(args...; mode=:LFASolver, M=0.0, linesearch=false, kwargs...), 
                :rsfn_fixed => (args...;kwargs...) -> rsfn!(args...; mode=:LFASolver, linesearch=true, adapt=false, kwargs...),
                :rsfn_adaptive => (args...;kwargs...) -> rsfn!(args...; mode=:LFASolver, linesearch=true, adapt=true, kwargs...))
                # :gd_ls => (args...;kwargs...) -> gd!(args...;kwargs..., linesearch=true)

rosenbrock_solvers = [:newton, :arc, :sfn, :rsfn_fixed, :rsfn_adaptive]
michalewicz_solvers = [:arc, :sfn, :rsfn_fixed, :rsfn_adaptive]
cutest_solvers = [:arc, :sfn, :rsfn_fixed, :rsfn_adaptive]