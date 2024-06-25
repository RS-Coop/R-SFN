using BenchmarkTools
using Statistics
using LinearAlgebra
using Zygote: pullback, gradient, hessian
using SFN: RHvpOperator, SFNStats, update!, elapsed
using DataFrames

function update_stats!(stats::DataFrame, s::SFNStats, extras::Tuple{Symbol, Union{String, Int64, Float64}}...)
    d = Dict(key=>getfield(s, key) for key in fieldnames(typeof(s)))
    
    for extra in extras
        d[extra[1]] = extra[2]
    end

    push!(stats, d)
end

include("arc.jl")
include("gd.jl")
include("newton.jl")
include("rsfn.jl")

#=
Solvers
=#

names = [:gd_ls, :newton_a1, :newton_ahalf, :newton_ls, :sfn, :rsfn_m1, :rsfn_glk, :arc]

labels = Dict(:gd_ls => "Gradient Descent (line-search)",
                :newton_a1 => "Newton (α=1)",
                :newton_ahalf => "Newton (α=0.5)",
                :newton_ls => "Newton (line-search)",
                :sfn => "SFN", 
                :rsfn_m1 => "R-SFN (M=1)",
                :rsfn_glk => "R-SFN (Gauss-Laguerre)",
                :rsfn_krylov => "R-SFN (KrylovKit)",
                :rsfn_eigen => "R-SFN (Eigen)",
                :arc => "ARC")

solvers = Dict(:gd_ls => (args...;kwargs...) -> gd!(args...;kwargs..., linesearch=true),
                :newton_a1 => (args...;kwargs...) -> newton!(args...; kwargs...),
                :newton_ahalf => (args...;kwargs...) -> newton!(args...; kwargs..., α=0.5),
                :newton_ls => (args...;kwargs...) -> newton!(args...; kwargs..., linesearch=true),
                :sfn => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=0.0, mode=:GLKSolver), 
                :rsfn_m1 => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=1.0, mode=:GLKSolver),
                :rsfn_glk => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:GLKSolver),
                :rsfn_glc => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:GLCSolver),
                :rsfn_krylov => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:KrylovSolver),
                :rsfn_lobpcg => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:LOBPCGSolver),
                :rsfn_eigen => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:EigenSolver),
                :rsfn_rn => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:RNSolver),
                :arc => (args...;kwargs...) -> arc!(args...; kwargs...))

analytic_solvers = [:gd_ls, :newton_ls, :rsfn_glk, :rsfn_krylov, :arc]
cutest_solvers = [:arc, :rsfn_glk, :rsfn_eigen]
# cutest_solvers = [:arc, :rsfn_glk, :rsfn_krylov]