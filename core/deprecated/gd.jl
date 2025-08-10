#=
GD solvers
=#

using Zygote: pullback, gradient, hessian

function gd!(x::S, f::F; itmax::I, time_limit::T, α=1e-3, linesearch::Bool=false, atol::T=1e-5, rtol::T=1e-6) where {T<:AbstractFloat, S<:AbstractVector{T}, F, I}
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
        if (elapsed(tic)>=time_limit) || (iterations==itmax)
            break
        end

        if linesearch
            function ϕ(t)
                stats.f_evals += 1
                return f(x-t*grads)
            end

            function dϕ(t)
                stats.f_evals += 1
                fg!(grads, x-t*grads)
                return dot(grads, -grads)
            end

            function ϕdϕ(t)
                stats.f_evals += 1
                phi = fg!(grads, x-t*grads)
                dphi = dot(grads, -grads)
                return (phi, dphi)
            end  

            α, _ = ls(ϕ, dϕ, ϕdϕ, 1.0, fval, dot(-grads, grads))
        end

        #step
        x .-= α*grads

        #compute function and gradient
        fval, back = pullback(f, x)
        grads .= back(one(fval))[1]

        g_norm = norm(grads)

        #update stats
        push!(stats.f_seq, fval)
        push!(stats.g_seq, g_norm)

        iterations += 1
    end

    #update some more stats
    stats.converged = converged
    stats.iterations = iterations
    stats.f_evals += iterations+1
    stats.hvp_evals = 0
    stats.run_time = elapsed(tic)
    stats.krylov_iterations = [0]

    return stats
end

function gd!(x::S, f::F1, fg!::F2, H::L; itmax::I, time_limit::T, α=1e-3, linesearch::Bool=false, atol::T=1e-5, rtol::T=1e-6) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2, L, I}
    tic = time_ns()
    
    stats = Stats(T)
    converged = false
    iterations = 0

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
        if (elapsed(tic)>=time_limit) || (iterations==itmax)
            break
        end

        if linesearch
            function ϕ(t)
                stats.f_evals += 1
                return f(x-t*grads)
            end

            function dϕ(t)
                stats.f_evals += 1
                fg!(grads, x-t*grads)
                return dot(grads, -grads)
            end

            function ϕdϕ(t)
                stats.f_evals += 1
                phi = fg!(grads, x-t*grads)
                dphi = dot(grads, -grads)
                return (phi, dphi)
            end  

            α, _ = ls(ϕ, dϕ, ϕdϕ, 1.0, fval, dot(-grads, grads))
        end

        #step
        x .-= α*grads

        #compute function and gradient
        fval = fg!(grads, x)
        g_norm = norm(grads)

        #update stats
        push!(stats.f_seq, fval)
        push!(stats.g_seq, g_norm)

        iterations += 1
    end

    #update some more stats
    stats.converged = converged
    stats.iterations = iterations
    stats.f_evals += iterations+1
    stats.hvp_evals = 0
    stats.run_time = elapsed(tic)
    stats.krylov_iterations = [0]

    return stats
end

