using BenchmarkTools
using Statistics
using LinearAlgebra
using Zygote: pullback, gradient, hessian
using QuasiNewton
using QuasiNewton: rsfn!, arc!, RHvpOperator, Stats, update!, elapsed
using DataFrames

function update_stats!(stats::DataFrame, s::Stats, extras::Tuple{Symbol, Union{String, Int64, Float64}}...)
    d = Dict(key=>getfield(s, key) for key in fieldnames(typeof(s)))
    
    for extra in extras
        d[extra[1]] = extra[2]
    end

    push!(stats, d)
end

include("gd.jl")
include("newton.jl")

#=
Solvers
=#

names = [:gd_ls, :newton_a1, :newton_ahalf, :newton_ls, :sfn, :rsfn_m1, :rsfn_glk, :arc]

labels = Dict(:gd_ls => "Gradient Descent (Line-search)",
                :newton_a1 => "Newton (α=1)",
                :newton_ahalf => "Newton (α=0.5)",
                :newton_ls => "Newton (Line-search)",
                :newton_test => "Newton Test",
                :sfn => "SFN", 
                :rsfn_m1 => "R-SFN (M=1)",
                :rsfn_glk => "R-SFN (Gauss-Laguerre)",
                :rsfn_gck => "R-SFN (Gauss-Chebyshev)",
                :rsfn_krylov => "R-SFN (KrylovKit)",
                :rsfn_nystrom=> "R-SFN (Nystrom)",
                :rsfn_eigen => "R-SFN (Eigen)",
                :rsfn_lfa => "R-SFN (LFA)",
                :arc => "ARC")

solvers = Dict(:gd_ls => (args...;kwargs...) -> gd!(args...;kwargs..., linesearch=true),
                :newton_a1 => (args...;kwargs...) -> newton!(args...; kwargs...),
                :newton_ahalf => (args...;kwargs...) -> newton!(args...; kwargs..., α=0.5),
                :newton_ls => (args...;kwargs...) -> newton!(args...; kwargs..., linesearch=true),
                :newton_test => (args...;kwargs...) -> QuasiNewton.newton!(args...; kwargs..., linesearch=true, posdef=false),
                :sfn => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=0.0, mode=:GLKSolver), 
                :rsfn_m1 => (args...;kwargs...) -> rsfn!(args...; kwargs..., M=1.0, mode=:GLKSolver),
                :rsfn_glk => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:GLKSolver),
                :rsfn_gck => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:GCKSolver),
                :rsfn_krylov => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:KrylovSolver),
                :rsfn_nystrom => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:NystromSolver),
                :rsfn_eigen => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:EigenSolver),
                :rsfn_lfa => (args...;kwargs...) -> rsfn!(args...; kwargs..., linesearch=true, mode=:LFASolver),
                :arc => (args...;kwargs...) -> arc!(args...; kwargs...))

# analytic_solvers = [:gd_ls, :newton_ls, :rsfn_glk, :arc]
# analytic_solvers = [:arc, :rsfn_glk, :rsfn_gck, :rsfn_lfa]
# analytic_solvers = [:arc, :rsfn_lfa, :newton_ls, :newton_test]
analytic_solvers = [:arc, :rsfn_lfa]
# cutest_solvers = [:arc, :rsfn_glk, :rsfn_gck, :rsfn_eigen, :rsfn_lfa]
# cutest_solvers = [:arc, :rsfn_glk, :rsfn_gck, :rsfn_lfa]
cutest_solvers = [:arc, :rsfn_lfa]