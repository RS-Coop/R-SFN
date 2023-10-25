using BenchmarkTools
using Statistics
using LinearAlgebra
using Zygote: pullback, gradient, hessian
using SFN: RHvpOperator, SFNStats, update!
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
                :newton_a1 => (args...) -> newton!(args...),
                :newton_ahalf => (args...) -> newton!(args..., α=0.5),
                :newton_ls => (args...) -> newton!(args..., linesearch=true),
                :sfn => (args...) -> rsfn!(args..., M=0.0), 
                :rsfn_m1 => (args...) -> rsfn!(args..., M=1.0),
                :rsfn_ls => (args...) -> rsfn!(args..., M=1.0, linesearch=true),
                :arc => arc!)

sfn_labels = Dict(:sfn => "SFN", 
                    :rsfn_m1 => "R-SFN (M=1)",
                    :rsfn_ls => "R-SFN (line-search)")

sfn_solvers = Dict(:sfn => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=0.0), 
                    :rsfn_m1 => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=1.0),
                    :rsfn_ls => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=1.0, linesearch=true))