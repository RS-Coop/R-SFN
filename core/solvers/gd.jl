#=
GD solvers
=#

function gd!(x::S, f::F; itmax::I, time_limit::T, α=1e-3, tol::T=1e-6) where {T<:AbstractFloat, S<:AbstractVector{T}, F, I}
    tic = time_ns()
    
    stats = SFNStats(T)

    grads = similar(x)

    converged = false
    iterations = 0

    while iterations<itmax+1
        #compute function and gradient
        fval, back = pullback(f, x)
        grads .= back(one(fval))[1]

        g_norm = norm(grads)

        #update stats
        push!(stats.f_seq, fval)
        push!(stats.g_seq, g_norm)

        #check gradient norm
        if g_norm <= tol
            converged = true
            break
        end

        #check other exit conditions
        if (elapsed(tic)>=time_limit) || (iterations==itmax+1)
            break
        end

        #step
        x .-= α*grads

        iterations += 1
    end

    #update some more stats
    stats.converged = converged
    stats.iterations = iterations
    stats.hvp_evals = 0
    stats.run_time = elapsed(tic)

    return stats
end

function gd!(x::S, f::F1, fg!::F2, H::L; itmax::I, time_limit::T, α=1e-3, tol::T=1e-6) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2, L, I}
    tic = time_ns()
    
    stats = SFNStats(T)

    grads = similar(x)

    converged = false
    iterations = 0

    while iterations<itmax+1
        #compute function and gradient
        fval = fg!(grads, x)
        g_norm = norm(grads)

        #update stats
        push!(stats.f_seq, fval)
        push!(stats.g_seq, g_norm)

        #check gradient norm
        if g_norm <= tol
            converged = true
            break
        end

        #check other exit conditions
        if (elapsed(tic)>=time_limit) || (iterations==itmax+1)
            break
        end

        #step
        x .-= α*grads
    end

    #update some more stats
    stats.converged = converged
    stats.iterations = iterations
    stats.hvp_evals = 0
    stats.run_time = elapsed(tic)

    return stats
end

