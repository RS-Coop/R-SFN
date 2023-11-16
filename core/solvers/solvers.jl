using BenchmarkTools
using Statistics
using LinearAlgebra
using Zygote: pullback, gradient, hessian
using SFN: RHvpOperator, SFNStats, update!, elapsed
using DataFrames

function update_stats!(stats::DataFrame, s::SFNStats, key::Symbol, name::String)
    d = Dict(key=>getfield(s, key) for key in fieldnames(typeof(s)))
    d[key] = name

    push!(stats, d)
end

include("arc.jl")
include("gd.jl")
include("newton.jl")
include("rsfn.jl")

#=
Solvers
=#

names = [:gd, :newton_a1, :newton_ahalf, :newton_ls, :sfn, :rsfn_m1, :rsfn_ls, :arc]

labels = Dict(:gd => "Gradient Descent",
                :newton_a1 => "Newton (α=1)",
                :newton_ahalf => "Newton (α=0.5)",
                :newton_ls => "Newton (line-search)",
                :sfn => "SFN", 
                :rsfn_m1 => "R-SFN (M=1)",
                :rsfn_ls => "R-SFN (line-search)",
                :arc => "ARC")

solvers = Dict(:gd => gd!,
                :newton_a1 => (args...;kwargs...) -> newton!(args...; kwargs...),
                :newton_ahalf => (args...;kwargs...) -> newton!(args...; kwargs..., α=0.5),
                :newton_ls => (args...;kwargs...) -> newton!(args...; kwargs..., linesearch=true),
                :sfn => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=0.0), 
                :rsfn_m1 => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=1.0),
                :rsfn_ls => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=1.0, linesearch=true),
                :arc => (args...;kwargs...) -> arc!(args...; kwargs...))

analytic_solvers = [:gd, :newton_ls, :sfn, :rsfn_m1, :rsfn_ls, :arc]
cutest_solvers = [:newton_ls, :rsfn_ls, :arc]