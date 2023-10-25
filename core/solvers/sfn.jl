#=
SFN step
=#

function sfn_step!(x::S, f::F, grads::S, hess::H) where {S<:AbstractVector{<:AbstractFloat}, F, H}
    hess = hess(x)
    D, V = eigen(Symmetric(hess + 1e-6*I(size(hess,2))))
    @. D = inv(abs(D))
    hess .= V*Diagonal(D)*transpose(V)

    x .-= hess*grads
end

#=
SFN benchmark
=#

function eval_sfn(f, n)
	return @benchmark sfn_step!(x, $f, grads, hess) setup=begin; x=randn($n); grads=gradient($f,x)[1]; hess=x->hessian($f, x);end
end

function eval_sfn(f, hess, n)
	return @benchmark sfn_step!(x, $f, grads, $hess) setup=begin; x=randn($n); grads=gradient($f,x)[1];end
end