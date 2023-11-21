using ProfileView

include("solvers/solvers.jl")

# mutable struct Rosenbrock{S<:AbstractVector{<:AbstractFloat}, F}
#     x0::S
#     f::F
# end

# function Rosenbrock(dim::Int)
#     return Rosenbrock(zeros(dim), rosenbrock)
# end

# function rosenbrock(x::S) where {T, S<:AbstractVector{T}}
#     res = zero(T)
#     @simd for i = 1:size(x,1)-1
#         @inbounds res += 100*(x[i+1]-x[i]^2)^2 + (1-x[i])^2
#     end
#     return res
# end

# problem = Rosenbrock(10000)

# f = problem.f
# x0 = problem.x0

using CUTEst, NLPModels

# prob = "CYCLOOCFLS"
# prob = "FBRAIN3LS"
# prob = "SPARSINE"
# prob = "NELSONLS"
prob = "CERI651ALS"

nlp = CUTEstModel(prob)

x0 = nlp.meta.x0
f(x) = obj(nlp, x)
fg!(g, x) = objgrad!(nlp, x, g)[1]
H(x) = hess_op(nlp, x)

# # stats = arc!(copy(x0), f, itmax=100, time_limit=60.0)
# @profview arc!(copy(x0), f, fg!, H, itmax=Inf, time_limit=10.0)
# @profview arc!(copy(x0), f, fg!, H, itmax=Inf, time_limit=10.0)
# stats = arc!(copy(x0), f, fg!, H, itmax=Inf, time_limit=60.0, krylov_order=10)

# println("ARC")
# println(stats.converged)
# println(stats.iterations)
# println(stats.hvp_evals)
# println(stats.run_time)
# println(length(stats.f_seq), stats.f_seq[1:2], stats.f_seq[length(stats.f_seq)-1:length(stats.f_seq)])

# println()

# stats = rsfn!(copy(x0), f, itmax=Inf, time_limit=600.0, M=0.0, quad_order=40, krylov_order=10, linesearch=true)
# @profview rsfn!(copy(x0), f, fg!, H, itmax=Inf, time_limit=10.0, M=0.0, quad_order=2)
# @profview rsfn!(copy(x0), f, fg!, H, itmax=Inf, time_limit=10.0, M=0.0, quad_order=2)
stats = rsfn!(copy(x0), f, fg!, H, itmax=Inf, time_limit=30.0, quad_order=50, krylov_order=1, linesearch=true)

println("RSFN")
println(stats.converged)
println(stats.iterations)
println(stats.hvp_evals)
println(stats.run_time)
println(length(stats.f_seq), stats.f_seq[1:2], stats.f_seq[length(stats.f_seq)-1:length(stats.f_seq)])

finalize(nlp)

# using FastGaussQuadrature: gausslaguerre
# using Krylov: CgLanczosShiftSolver, cg_lanczos_shift!
# using SFN: LHvpOperator
# using BenchmarkTools

# x = x0
# solver = CgLanczosShiftSolver(size(x,1), size(x,1), 41, Vector{Float64})

# grads = similar(x)

# fval = fg!(grads, x)
# g_norm = norm(grads)

#ARC
# Hv = H(x)

# shifts = 10.0 .^ (collect(-20.0:1.0:20.0))
# shifts = 10.0 .^ (collect(0.0:1.0:9.0))

# @benchmark cg_lanczos_shift!(solver, Hv, grads, shifts, check_curvature=true)

#RSFN
# Hv = LHvpOperator(H, x)

# nodes, weights = gausslaguerre(41, 0.0, reduced=true)

# @. weights = (2/pi)*weights*exp(nodes)
# @. nodes = nodes^2

# λ = 1.0*g_norm

# shifts = nodes .+ λ

# @benchmark cg_lanczos_shift!(solver, Hv, grads, shifts, itmax=10)

# @benchmark mul!(copy(x), H(x), grads)
# @benchmark mul!(copy(x), LHvpOperator(H, x), grads)

