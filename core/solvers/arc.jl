using ADNLPModels: ADNLPModel
using AdaptiveRegularization: ARCqKOp

#=
ARC solvers
=#
function arc!(x::S, f::F, itmax::Int) where {T<:AbstractFloat, S<:AbstractVector{T}, F}

	nlp = ADNLPModel(f, x)
	
	stats = ARCqKOp(nlp; max_iter=itmax)

	if (stats.status == :first_order) || (stats.status == :acceptable)
		converged = true
	else
		converged = false
	end

	sfn_stats = SFNStats(converged, stats.iter, nlp.counters.neval_hprod, stats.elapsed_time, Float64[], Float64[])
	
	return sfn_stats
end

function arc!(nlp::N, itmax::Int) where {N}
	
	stats = ARCqKOp(nlp; max_iter=itmax)

	if (stats.status == :first_order) || (stats.status == :acceptable)
		converged = true
	else
		converged = false
	end

	sfn_stats = SFNStats(converged, stats.iter, nlp.counters.neval_hprod, stats.elapsed_time, Float64[], Float64[])
	
	return sfn_stats
end