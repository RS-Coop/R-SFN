using BenchmarkTools
import LinearAlgebra as LA
using Krylov: SymmlqSolver, symmlq!
using Zygote: pullback, gradient, hessian
using SFN: SFNOptimizer, HvpOperator, RHvpOperator, LHvpOperator, step!

###############################################################################

#=
Optimization Methods
=#

function gradient_descent!(x::S, f::F; α=1e-3, itmax::Int=1000) where {T<:AbstractFloat, S<:AbstractVector{T}, F}
    fval = []

    grads = similar(x)

    for i = 1:itmax
        #construct gradient and hvp operator
        loss, back = pullback(f, x)
        grads .= back(one(loss))[1]

        push!(fval, loss)

        if norm(grads) <= sqrt(eps(T))
            return
        end

        x .-= α*grads
    end

    return fval
end

function gradient_descent!(x::S, f::F1, g!::F2; α=1e-3, itmax::Int=1000) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2}
    fval = []

    grads = similar(x)

    for i = 1:itmax
        #construct gradient and hvp operator
        loss = f(x)
        g!(x, grads)

        push!(fval, loss)

        if norm(grads) <= sqrt(eps(T))
            return
        end

        x .-= α*grads
    end

    return fval
end

function newton!(x::S, f::F; α=1e0, itmax::Int=1000) where {T<:AbstractFloat, S<:AbstractVector{T}, F}
    solver = SymmlqSolver(size(x,1), size(x,1), S)
    fval = []

    grads = similar(x)

    for i = 1:itmax
        #construct gradient and hvp operator
        loss, back = pullback(f, x)
        grads .= back(one(loss))[1]

        push!(fval, loss)

        if norm(grads) <= sqrt(eps(T))
            return
        end

        Hv = RHvpOperator(f, x, power=1)

        symmlq!(solver, Hv, grads)

        x .-= α*solver.x
    end

    return fval
end

function newton!(x::S, f::F1, g!::F2, H::L; α=1e0, itmax::Int=1000) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2, L}
    solver = SymmlqSolver(size(x,1), size(x,1), S)
    fval = []

    grads = similar(x)

    for i = 1:itmax
        #construct gradient and hvp operator
        loss = f(x)
        g!(x, grads)

        push!(fval, loss)

        if norm(grads) <= sqrt(eps(T))
            return
        end

        Hv = H(x)

        symmlq!(solver, Hv, grads)

        x .-= α*solver.x
    end

    return fval
end

function newton_step!(solver::SymmlqSolver, x::S, f::F, grads::S, Hv::HvpOperator) where {S<:AbstractVector{<:AbstractFloat}, F}
    symmlq!(solver, Hv, grads)

    x .-= solver.x[1]
end

function newton_step!(x::S, f::F, grads::S, hess::H) where {S<:AbstractVector{<:AbstractFloat}, F, H}
    hess = hess(x)
    x .-= LA.Symmetric(hess+1e-6*LA.I(size(hess,2)))\grads
end

function sfn_step!(x::S, f::F, grads::S, hess::H) where {S<:AbstractVector{<:AbstractFloat}, F, H}
    hess = hess(x)
    D, V = LA.eigen(LA.Symmetric(hess + 1e-6*LA.I(size(hess,2))))
    @. D = inv(abs(D))
    hess .= V*LA.Diagonal(D)*transpose(V)

    x .-= hess*grads
end

###############################################################################

#=
Benchmark Functions
=#

function eval_newton(f, n)
	solver = SymmlqSolver(n, n, 1, Vector{Float64})

	return @benchmark newton_step!($solver, x, $f, grads, Hv) setup=begin; x=randn($n); grads=gradient($f,x)[1]; Hv=RHvpOperator($f, x, power=1);end
end

function eval_newton(f, hess, n)
	return @benchmark newton_step!(x, $f, grads, $hess) setup=begin; x=randn($n); grads=gradient($f,x)[1];end
end

function eval_sfn(f, n)
	return @benchmark sfn_step!(x, $f, grads, hess) setup=begin; x=randn($n); grads=gradient($f,x)[1]; hess=x->hessian($f, x);end
end

function eval_sfn(f, hess, n)
	return @benchmark sfn_step!(x, $f, grads, $hess) setup=begin; x=randn($n); grads=gradient($f,x)[1];end
end

function eval_rsfn(f, n, M=1, quad_order=20)
	opt = RSFNOptimizer(n, M=M, quad_order=quad_order)

	return @benchmark step!($opt, x, $f, grads, Hv) setup=begin; x=randn($n); grads=gradient($f,x)[1]; Hv=RHvpOperator($f, x);end
end
