# using SFN: SFNOptimizer, step!, minimize!
using FastGaussQuadrature: gausslaguerre
using Krylov: CgLanczosShiftSolver, cg_lanczos_shift!
using SFN: LHvpOperator

#=
R-SFN solvers
=#
function rsfn!(x::S, f::F; itmax::I, time_limit::T, M::T=1.0, quad_order::Int=100, krylov_order::Int=0, linesearch::Bool=false) where {T<:AbstractFloat, S<:AbstractVector{T}, F, I}
	opt = SFNOptimizer(size(x,1), M=M, quad_order=quad_order, krylov_order=krylov_order)

	stats = minimize!(opt, x, f, linesearch=linesearch, itmax=itmax, time_limit=time_limit)

	return stats
end

function rsfn!(x::S, f::F1, fg!::F2, H::L; itmax::I, time_limit::T, M::T=1.0, quad_order::Int=100, krylov_order::Int=0, linesearch::Bool=false, tol::T=1e-6) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2, L, I}
	# opt = SFNOptimizer(size(x,1), M=M, quad_order=quad_order, krylov_order=krylov_order)

	# stats = minimize!(opt, x, f, fg!, H, linesearch=linesearch, itmax=itmax, time_limit=time_limit)

	# return stats

	#setup hvp operator
    Hv = LHvpOperator(H, x)

	nodes, weights = gausslaguerre(quad_order, 0.0, reduced=true)

	@. weights = (2/pi)*weights*exp(nodes)
    @. nodes = nodes^2

	solver = CgLanczosShiftSolver(size(x,1), size(x,1), quad_order, S)

	tic = time_ns()
    
    stats = SFNStats(T)
    
    grads = similar(x)

    converged = false
    iterations = 0
	# nprod = 0
    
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
        #compute regularization
		λ = M*g_norm

		#compute shifts
		shifts = nodes .+ λ

		# Hv = H(x)

		#compute CG Lanczos quadrature integrand ((tᵢ²+λₖ)I+Hₖ²)⁻¹gₖ
		cg_lanczos_shift!(solver, Hv, grads, shifts, itmax=krylov_order)
		# print(solver.converged)

		#evaluate integral and update
		# if linesearch
		# 	p = zero(x) #NOTE: Can we not allocate new space for this somehow?

		# 	@simd for i in eachindex(shifts)
		# 		@inbounds p .-= opt.quad_weights[i]*opt.krylov_solver.x[i]
		# 	end

		# 	search!(x, p, f, fval, λ)
		# else
		for i in eachindex(shifts)
			x .-= weights[i]*solver.x[i]
		end
		# end

		#update hvp operator
        update!(Hv, x)

		#update hvp operations
        # nprod += Hv.nprod

        #increment
        iterations += 1
    end

    #update stats
    stats.converged = converged
    stats.iterations = iterations
    stats.hvp_evals = Hv.nProd
    stats.run_time = elapsed(tic)

    return stats

end

#=
Benchmark Functions
=#

# function eval_rsfn(f, n, M=1, quad_order=20)
# 	opt = SFNOptimizer(n, M=M, quad_order=quad_order)

# 	return @benchmark step!($opt, x, $f, grads, Hv) setup=begin; x=randn($n); grads=gradient($f,x)[1]; Hv=RHvpOperator($f, x);end
# end
