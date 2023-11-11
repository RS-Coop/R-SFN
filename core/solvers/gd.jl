#=
GD solvers
=#

function gd!(x::S, f::F, itmax::Int; α=1e-3, tol::T=1e-6) where {T<:AbstractFloat, S<:AbstractVector{T}, F}
    stats = SFNStats(T)

    grads = similar(x)

    converged = false
    iterations = itmax

    tic = time_ns()

    for i = 1:itmax+1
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
            iterations = i-1
            break
        end

        if i==itmax+1
            break
        end

        #step
        x .-= α*grads
    end

    toc = elapsed(tic)

    #update some more stats
    stats.converged = converged
    stats.iterations = iterations
    stats.hvp_evals = 0
    stats.run_time = toc

    return stats
end

function gd!(x::S, f::F1, fg!::F2, H::L, itmax::Int; α=1e-3, tol::T=1e-6) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2, L}
    stats = SFNStats(T)

    grads = similar(x)

    converged = false
    iterations = itmax

    tic = time_ns()

    for i = 1:itmax+1
        #compute function and gradient
        fval = fg!(grads, x)
        g_norm = norm(grads)

        #update stats
        push!(stats.f_seq, fval)
        push!(stats.g_seq, g_norm)

        #check gradient norm
        if g_norm <= tol
            converged = true
            iterations = i-1
            break
        end

        if i==itmax+1
            break
        end

        #step
        x .-= α*grads
    end

    toc = elapsed(tic)

    #update some more stats
    stats.converged = converged
    stats.iterations = iterations
    stats.hvp_evals = 0
    stats.run_time = toc

    return stats
end

