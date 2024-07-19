using CUTEst, NLPModels
using ProfileView
using QuasiNewton: SFNOptimizer, minimize!

problem = "DIXMAANI"

nlp = CUTEstModel(problem)

x0 = nlp.meta.x0
f(x) = obj(nlp, x)
fg!(g, x) = objgrad!(nlp, x, g)[1]
H(x) = hess_op(nlp, x)

println(size(x0,1))

opt = SFNOptimizer(size(x0,1), :KrylovSolver, M=1.0, linesearch=true, atol=1e-5, rtol=1e-6)

#compile
@profview minimize!(opt, copy(x0), f, fg!, H, itmax=1)

# @time minimize!(opt, copy(x0), f, fg!, H, itmax=1)

#profile
@profview minimize!(opt, copy(x0), f, fg!, H, itmax=1)

# @time minimize!(opt, copy(x0), f, fg!, H, itmax=1)

# @code_warntype minimize!(opt, copy(x0), f, fg!, H, itmax=2)

finalize(nlp)

###########################################################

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

# mutable struct Michalewicz{S<:AbstractVector{<:AbstractFloat}, F}
#     x0::S
#     f::F
# end

# function Michalewicz(dim::Int)
#     return Michalewicz(rand(Float64, dim)*pi, michalewicz)
# end

# function michalewicz(x::S) where S<:AbstractVector
#     res = 0.0
#     m = 10
#     @simd for i in eachindex(x)
#         @inbounds res += sin(x[i])*(sin((i*x[i]*2)/pi))^(2*m)
#     end
#     return -res
# end

# #
# using Plots

# problem = Rosenbrock(10)

# f = problem.f
# x0 = problem.x0

# opt = SFNOptimizer(size(x0,1), :NystromDefiniteSolver, M=1.0, linesearch=false)

# stats = minimize!(opt, copy(x0), f, itmax=100)

# show(stats)

# plot(xlabel="Iteration",
#         ylabel="Function Value",
#         legend=:topright,
#         yaxis=:log)

# plot!(collect(0:length(stats.f_seq)-1), stats.f_seq, w=3, label="R-SFN")

# savefig("logs/figures/rosenbrock_f.pdf")

#compile
# @profview minimize!(opt, copy(x0), f, itmax=1)

# @time minimize!(opt, copy(x0), f, itmax=1)

#profile
# @profview minimize!(opt, copy(x0), f, itmax=5)

# @time minimize!(opt, copy(x0), f, itmax=5)

# minimize!(opt, copy(x0), f, itmax=1)