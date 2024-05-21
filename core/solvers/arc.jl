using Krylov: CgLanczosShiftSolver, cg_lanczos_shift!

function cubic_subprob(d::S, fval::T, grads::S, Hv::H) where {T<:AbstractFloat, S<:AbstractVector{T}, H}
    res = similar(grads)
    mul!(res, Hv, d)
    return fval + dot(grads,d) + 0.5*dot(d, res)
end

function arc!(x::S, f::F; itmax::I, time_limit::T, α::T=10.0, η1::T=0.1, η2::T=0.75, γ1::T=0.1, γ2::T=5.0, atol::T=1e-5, rtol::T=1e-6, krylov_order::Int=0) where {T<:AbstractFloat, S<:AbstractVector{T}, F, I}
    #shifts
    shifts = 10.0 .^ (collect(-10.0:0.5:20.0))

    # println(shifts)
    # tic = time_ns()

    #setup cg solver tolerances
    ζ = 0.5
    ξ = T(0.01)
    cg_atol = a -> max(sqrt(eps(T)), min(ξ, ξ*a^(1+ζ)))
    cg_rtol = a -> max(sqrt(eps(T)), min(ξ, ξ*a^(ζ)))

	solver = CgLanczosShiftSolver(size(x,1), size(x,1), length(shifts), S)
    Hv = RHvpOperator(f, x, power=1)

    # if krylov_order == 0
    #     krylov_order = size(x,1)
    # end

    tic = time_ns()
    
    stats = SFNStats(T)
    converged = false
    iterations = 0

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

        #solver callback
        #exits when at least one solution that will work has been found
        cb = (slv) -> begin
            for i = eachindex(shifts)
                if !slv.not_cv[i] && (norm(slv.x[i]) / shifts[i] - α > 0)
                    return true
                end
            end
            return false
        end

        #solve subproblem
        cg_lanczos_shift!(solver, Hv, -grads, shifts, itmax=krylov_order, timemax=time_limit-time, check_curvature=true, atol=cg_atol(g_norm), rtol=cg_rtol(g_norm), callback=cb)

        push!(stats.krylov_iterations, solver.stats.niter)

        i = findfirst(solver.converged)

        if i===nothing
            stats.status = "solver failed"
            break
        end

        j = argmin(abs.(α*shifts[i:end]-norm.(solver.x[i:end]))) + i-1

        success = false
        shift_failure = false
        α_new = α

        while success == false
            stats.f_evals += 1

            ρ = (fval - f(x+solver.x[j]))/(fval - cubic_subprob(solver.x[j], fval, grads, Hv))

            #unsuccessful
            if ρ<η1
                α_new = α

                while α_new > γ1*α
                    if j == length(shifts)
                        stats.status = "no next shift"
                        shift_failure = true
                        break
                    end
                    α_new = norm(solver.x[j+1])/shifts[j+1]
                    j += 1
                end
                
            #successful
            else
                success = true

                #step
                x .+= solver.x[j]

                #very successful
                if ρ > η2
                    α_new = γ2*α
                else
                    α_new = α
                end
            end

            if shift_failure
                break
            end
        end

        α = α_new

        if α == Inf
            stats.status = "Regularization too large"
            break
        end

        if shift_failure
            break
        end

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

function arc!(x::S, f::F1, fg!::F2, H::L; itmax::I, time_limit::T, α::T=10.0, η1::T=0.1, η2::T=0.75, γ1::T=0.1, γ2::T=5.0, atol::T=1e-5, rtol::T=1e-6, krylov_order::Int=0) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2, L, I}
    #shifts
    shifts = 10.0 .^ (collect(-10.0:0.5:20.0))

    #setup cg solver tolerances
    ζ = 0.5
    ξ = T(0.01)
    cg_atol = a -> max(sqrt(eps(T)), min(ξ, ξ*a^(1+ζ)))
    cg_rtol = a -> max(sqrt(eps(T)), min(ξ, ξ*a^(ζ)))

	solver = CgLanczosShiftSolver(size(x,1), size(x,1), length(shifts), S)

    # if krylov_order == 0
    #     krylov_order = size(x,1)
    # end
    
    tic = time_ns()

    stats = SFNStats(T)
    converged = false
    iterations = 0
    nprod = 0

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

        #solver callback
        #exits when at least one solution that will work has been found
        cb = (slv) -> begin
            for i = eachindex(shifts)
                if !slv.not_cv[i] && (norm(slv.x[i]) / shifts[i] - α > 0)
                    return true
                end
            end
            return false
        end

        #solve subproblem
        Hv = H(x)
        cg_lanczos_shift!(solver, Hv, -grads, shifts, itmax=krylov_order, timemax=time_limit-time, check_curvature=true, atol=cg_atol(g_norm), rtol=cg_rtol(g_norm), callback=cb)

        push!(stats.krylov_iterations, solver.stats.niter)

        i = findfirst(solver.converged)
        # println(solver.converged)

        if i===nothing
            stats.status = "solver failed"
            break
        end

        j = argmin(abs.(α*shifts[i:end]-norm.(solver.x[i:end]))) + i-1

        success = false
        shift_failure = false
        α_new = α

        while success == false
            stats.f_evals += 1
            
            ρ = (fval - f(x+solver.x[j]))/(fval - cubic_subprob(solver.x[j], fval, grads, Hv))

            #unsuccessful
            if ρ<η1
                α_new = α

                while α_new > γ1*α
                    if j == length(shifts)
                        stats.status = "no next shift"
                        shift_failure = true
                        break
                    end
                    α_new = norm(solver.x[j+1])/shifts[j+1]
                    j += 1
                end
                
            #successful
            else
                # println("Accepted shift: ", shifts[j])

                success = true

                #step
                x .+= solver.x[j]

                #very successful
                if ρ > η2
                    α_new = γ2*α
                else
                    α_new = α
                end
            end

            if shift_failure
                break
            end
        end

        α = α_new

        if α == Inf
            stats.status = "regularization too large"
            break
        end

        if shift_failure
            break
        end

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


# using ADNLPModels: ADNLPModel
# using AdaptiveRegularization: ARCqKOp

# #=
# ARC solvers
# =#
# function arc!(x::S, f::F, itmax::Int) where {T<:AbstractFloat, S<:AbstractVector{T}, F}

# 	nlp = ADNLPModel(f, x)
	
# 	stats = ARCqKOp(nlp; max_iter=itmax)

# 	if (stats.status == :first_order) || (stats.status == :acceptable)
# 		converged = true
# 	else
# 		converged = false
# 	end

# 	sfn_stats = SFNStats(converged, stats.iter, nlp.counters.neval_hprod, stats.elapsed_time, Float64[], Float64[])
	
# 	return sfn_stats
# end

# function arc!(nlp::N, itmax::Int) where {N}
	
# 	stats = ARCqKOp(nlp; max_iter=itmax)

# 	if (stats.status == :first_order) || (stats.status == :acceptable)
# 		converged = true
# 	else
# 		converged = false
# 	end

# 	sfn_stats = SFNStats(converged, stats.iter, nlp.counters.neval_hprod, stats.elapsed_time, Float64[], Float64[])
	
# 	return sfn_stats
# end