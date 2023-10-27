# using AdaptiveRegularization

#=
ARC solvers
=#
function arc!(x::S, f::F, itmax::Int) where {T<:AbstractFloat, S<:AbstractVector{T}, F}
	return SFNStats(T)
end

function arc!(x::S, f::F1, fg!::F2, H::L, itmax::Int) where {T<:AbstractFloat, S<:AbstractVector{T}, F1, F2, L}
	return SFNStats(T)
end