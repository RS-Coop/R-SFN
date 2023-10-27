using SFN: SFNOptimizer, step!, minimize!

#=
R-SFN solvers
=#
function rsfn!(x::S, f::F, itmax::Int; M::T=1, quad_order::Int=100, krylov_order::Int=0, linesearch::Bool=false) where {T<:AbstractFloat, S<:AbstractVector{T}, F}
	opt = SFNOptimizer(size(x,1), M=M, quad_order=quad_order, krylov_order=krylov_order)

	stats = minimize!(opt, x, f, itmax=itmax, linesearch=linesearch)

	return stats
end

function rsfn!(x::S, f::F1, fg!::F2, H::L, itmax::Int; M::T=1, quad_order::Int=100, krylov_order::Int=0, linesearch::Bool=false) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2, L}
	opt = SFNOptimizer(size(x,1), M=M, quad_order=quad_order, krylov_order=krylov_order)

	stats = minimize!(opt, x, f, fg!, H, itmax=itmax, linesearch=linesearch)

	return stats
end

#=
Benchmark Functions
=#

# function eval_rsfn(f, n, M=1, quad_order=20)
# 	opt = SFNOptimizer(n, M=M, quad_order=quad_order)

# 	return @benchmark step!($opt, x, $f, grads, Hv) setup=begin; x=randn($n); grads=gradient($f,x)[1]; Hv=RHvpOperator($f, x);end
# end
