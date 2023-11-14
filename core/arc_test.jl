include("solvers/solvers.jl")

mutable struct Rosenbrock{S<:AbstractVector{<:AbstractFloat}, F}
    x0::S
    f::F
end

function Rosenbrock(dim::Int)
    return Rosenbrock(zeros(dim), rosenbrock)
end

function rosenbrock(x::S) where {T, S<:AbstractVector{T}}
    res = zero(T)
    @simd for i = 1:size(x,1)-1
        @inbounds res += 100*(x[i+1]-x[i]^2)^2 + (1-x[i])^2
    end
    return res
end

problem = Rosenbrock(200)

f = problem.f
x0 = problem.x0

stats = arc!(x0, f, itmax=Inf, time_limit=5.0)

println(stats.converged)
println(stats.iterations)
println(stats.hvp_evals)
println(stats.run_time)
println(stats.f_seq)