using ProfileView
using LinearOperators: opEye, Matrix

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

# prob = "CYCLOOCFLS" #big #RSFN does better here, doesn't converge
# prob = "FBRAIN3LS" #small #ARC succeeds and RSFN seems close, but can't quite do it, maybe not taking as big of steps as possible
# prob = "SPARSINE" #big #ARC does better here and unclear why RSFN does poorly
# prob = "NELSONLS" #small #does better than ARC but doesn't converge due to too small steps, maybe change decrement condition
# prob = "HAHN1LS" #small #problems because huge magnitude eigenvalues
# prob = "SBRYBND" #big #problems large negative eigenvalue of 1e13
# prob = "ARGLINC" #medium
# prob = "DJTL"
# prob = "BOX"
prob = "MISRA1CLS"

nlp = CUTEstModel(prob)

x0 = nlp.meta.x0
f(x) = obj(nlp, x)
fg!(g, x) = objgrad!(nlp, x, g)[1]
H(x) = hess_op(nlp, x)

println("Dimension: ", length(x0))
println()

# # stats = arc!(copy(x0), f, itmax=100, time_limit=60.0)
# @profview arc!(copy(x0), f, fg!, H, itmax=Inf, time_limit=10.0)
# @profview arc!(copy(x0), f, fg!, H, itmax=Inf, time_limit=10.0)
# stats = arc!(copy(x0), f, fg!, H, itmax=Inf, time_limit=60.0, krylov_order=0)

# println("ARC")
# println(stats.converged)
# println(stats.iterations)
# println(stats.hvp_evals)
# println(stats.run_time)
# # println(stats.krylov_iterations[1:2], stats.krylov_iterations[end-1:end])
# println([stats.f_seq[1], stats.f_seq[end]])

# println()

# stats = rsfn!(copy(x0), f, itmax=Inf, time_limit=600.0, M=0.0, quad_order=40, krylov_order=10, linesearch=true)
# @profview rsfn!(copy(x0), f, fg!, H, itmax=Inf, time_limit=10.0, M=0.0, quad_order=2)
# @profview rsfn!(copy(x0), f, fg!, H, itmax=Inf, time_limit=10.0, M=0.0, quad_order=2)
# stats = rsfn!(copy(x0), f, fg!, H, mode=:KrylovSolver, itmax=Inf, time_limit=60.0, linesearch=true)

# println("RSFN")
# println(stats.converged)
# println(stats.iterations)
# println(stats.hvp_evals)
# println(stats.run_time)
# println(stats.status)
# # println(stats.krylov_iterations[1:2], stats.krylov_iterations[end-1:end])
# println([stats.f_seq[1], stats.f_seq[end]])

# H_mat = Matrix(H(x0))
# evals = eigvals(Hermitian(H_mat))
# println()
# println(evals)
# println("Max eigenvalue: ", maximum(evals))
# println("Min eigenvalue: ", minimum(evals))

# using SFN: LHvpOperator
# using KrylovKit: eigsolve

# Hv = LHvpOperator(H, x0, power=1)
# evals, evecs, info = eigsolve(Hv, 1)
# println()
# println(evals)
# println(evecs)
# println(info)

###################################################################################################

# Hv = H(x0)
# grads = similar(x0)
# fg!(grads, x0)

# res = similar(x0)

# mul!(res, Hv, grads)
# println(norm(res))

# mul!(res, Hv, res)
# println(norm(res))

# mul!(res, Hv, res)
# println(norm(res))

# using FastGaussQuadrature: gausslaguerre
# using Krylov: CgLanczosShiftSolver, cg_lanczos_shift!
# using SFN: LHvpOperator
# using BenchmarkTools

# x = x0
# solver = CgLanczosShiftSolver(size(x,1), size(x,1), 41, Vector{Float64})

# grads = similar(x)

# fval = fg!(grads, x)
# g_norm = norm(grads)

# ARC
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

finalize(nlp)

