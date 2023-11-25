using SFN: SFNOptimizer, step!, minimize!

#=
R-SFN solvers
=#
function rsfn!(x::S, f::F; itmax::I, time_limit::T2, M::T1=1.0, quad_order::Int=100, krylov_order::Int=0, tol::T2=1e-6, linesearch::Bool=false) where {T1<:Real, T2<:AbstractFloat, S<:AbstractVector{T2}, F, I}
	opt = SFNOptimizer(size(x,1), M=M, linesearch=linesearch, quad_order=quad_order, krylov_order=krylov_order, atol=tol)

	stats = minimize!(opt, x, f, itmax=itmax, time_limit=time_limit)

	return stats
end

function rsfn!(x::S, f::F1, fg!::F2, H::L; itmax::I, time_limit::T2, M::T1=1.0, quad_order::Int=100, krylov_order::Int=0, tol::T2=1e-6, linesearch::Bool=false) where {T1<:Real, T2<:AbstractFloat, S<:AbstractVector{T2}, F1, F2, L, I}
	opt = SFNOptimizer(size(x,1), M=M, linesearch=linesearch, quad_order=quad_order, krylov_order=krylov_order, atol=tol)

	stats = minimize!(opt, x, f, fg!, H, itmax=itmax, time_limit=time_limit)

	return stats
end

#=
Benchmark Functions
=#

# function eval_rsfn(f, n, M=1, quad_order=20)
# 	opt = SFNOptimizer(n, M=M, quad_order=quad_order)

# 	return @benchmark step!($opt, x, $f, grads, Hv) setup=begin; x=randn($n); grads=gradient($f,x)[1]; Hv=RHvpOperator($f, x);end
# end
