using Krylov: krylov_workspace, krylov_solve!
using LineSearches: BackTracking

#=
Newton solvers
=#

function newton!(x::S, f::F; itmax::I, time_limit::T, α::T=1e0, linesearch::Bool=false, atol::T=1e-5, rtol::T=1e-6, krylov_order::Int=0) where {T<:AbstractFloat, S<:AbstractVector{T}, F, I}
    solver = krylov_workspace(Val(:symmlq), size(x,1), size(x,1), S)
    Hv = RHvpOperator(f, x, power=1)

    # if krylov_order == 0
    #     krylov_order = size(x,1)
    # end
    
    tic = time_ns()

    stats = Stats(T)
    converged = false
    iterations = 0

    if linesearch
        ls = BackTracking(order=3)
    end

    grads = similar(x)

    #compute function and gradient
    fval, back = pullback(f, x)
    grads .= back(one(fval))[1]

    g_norm = norm(grads)

    tol = atol + rtol*g_norm

    #update stats
    push!(stats.f_seq, fval)
    push!(stats.g_seq, g_norm)

    while iterations<itmax+1
        #check gradient norm
        if g_norm <= tol
            converged = true
            break
        end

        #check other exit conditions
        time = elapsed(tic)

        if (time>=time_limit) || (iterations==itmax)
            break
        end

        #step
        krylov_solve!(solver, Hv, grads, timemax=time_limit-time, itmax=krylov_order)

        push!(stats.krylov_iterations, solver.stats.niter)

        if linesearch
            function ϕ(t)
                stats.f_evals += 1
                return f(x-t*solver.x)
            end

            function dϕ(t)
                stats.f_evals += 1
                fg!(grads, x-t*solver.x)
                return dot(grads, -solver.x)
            end

            function ϕdϕ(t)
                stats.f_evals += 1
                phi = fg!(grads, x-t*solver.x)
                dphi = dot(grads, -solver.x)
                return (phi, dphi)
            end  

            α, _ = ls(ϕ, dϕ, ϕdϕ, 1.0, fval, dot(-solver.x, grads))
        end

        x .-= α*solver.x

        #compute function and gradient
        fval, back = pullback(f, x)
        grads .= back(one(fval))[1]

        g_norm = norm(grads)

        #update stats
        push!(stats.f_seq, fval)
        push!(stats.g_seq, g_norm)

        #update hvp operator
        update!(Hv, x)

        iterations += 1
    end

    #update some more stats
    stats.converged = converged
    stats.iterations = iterations
    stats.f_evals += iterations+1
    stats.hvp_evals = Hv.nprod
    stats.run_time = elapsed(tic)

    return stats
end

function newton!(x::S, f::F1, fg!::F2, H::L; itmax::I, time_limit::T, α::T=1e0, linesearch::Bool=false, atol::T=1e-5, rtol::T=1e-6, krylov_order::Int=0) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2, L, I}
    solver = krylov_workspace(Val(:symmlq), size(x,1), size(x,1), S)

    # if krylov_order == 0
    #     krylov_order = size(x,1)
    # end

    tic = time_ns()

    stats = Stats(T)
    converged = false
    iterations = 0
    nprod = 0

    if linesearch
        ls = BackTracking(order=3)
    end

    grads = similar(x)

    #compute function and gradient
    fval = fg!(grads, x)
    g_norm = norm(grads)

    tol = atol + rtol*g_norm

    #update stats
    push!(stats.f_seq, fval)
    push!(stats.g_seq, g_norm)

    while iterations<itmax+1
        #check gradient norm
        if g_norm <= tol
            converged = true
            break
        end

        #check other exit conditions
        time = elapsed(tic)

        if (time>=time_limit) || (iterations==itmax)
            break
        end

        #step
        Hv = H(x)
        krylov_solve!(solver, Hv, grads, itmax=krylov_order, timemax=time_limit-time)

        push!(stats.krylov_iterations, solver.stats.niter)

        if linesearch
            function ϕ(t)
                stats.f_evals += 1
                return f(x-t*solver.x)
            end

            function dϕ(t)
                stats.f_evals += 1
                fg!(grads, x-t*solver.x)
                return dot(grads, -solver.x)
            end

            function ϕdϕ(t)
                stats.f_evals += 1
                phi = fg!(grads, x-t*solver.x)
                dphi = dot(grads, -solver.x)
                return (phi, dphi)
            end  

            α, _ = ls(ϕ, dϕ, ϕdϕ, 1.0, fval, dot(-solver.x, grads))
        end

        x .-= α*solver.x

        #compute function and gradient
        fval = fg!(grads, x)
        g_norm = norm(grads)

        #update stats
        push!(stats.f_seq, fval)
        push!(stats.g_seq, g_norm)

        #update hvp operations
        nprod += Hv.nprod

        iterations += 1
    end

    #update some more stats
    stats.converged = converged
    stats.iterations = iterations
    stats.f_evals += iterations+1
    stats.hvp_evals = nprod
    stats.run_time = elapsed(tic)

    return stats
end

#=
Newton step
=#

# function newton_step!(solver::SymmlqSolver, x::S, f::F, grads::S, Hv::RHvpOperator) where {S<:AbstractVector{<:AbstractFloat}, F}
#     symmlq!(solver, Hv, grads)

#     x .-= solver.x[1]
# end

# function newton_step!(x::S, f::F, grads::S, hess::H) where {S<:AbstractVector{<:AbstractFloat}, F, H}
#     hess = hess(x)
#     x .-= Symmetric(hess+1e-6*I(size(hess,2)))\grads
# end

# #=
# Newton benchmark
# =#

# function eval_newton(f, n)
# 	solver = SymmlqSolver(n, n, 1, Vector{Float64})

# 	return @benchmark newton_step!($solver, x, $f, grads, Hv) setup=begin; x=randn($n); grads=gradient($f,x)[1]; Hv=RHvpOperator($f, x, power=1);end
# end

# function eval_newton(f, hess, n)
# 	return @benchmark newton_step!(x, $f, grads, $hess) setup=begin; x=randn($n); grads=gradient($f,x)[1];end
# end