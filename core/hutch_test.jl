using LinearAlgebra

function eigmean_hutch(Hv::Matrix{T}, m=Int(ceil(sqrt(size(Hv, 1))))) where{T}
	m = m÷3
	n = size(Hv, 1)
	trace = 0.0
	S = rand([-1.,1.], n, m)
	G = rand([-1.,1.], n, m)
	Q = Matrix(qr(Hv*Hv*S).Q)
	temp = Matrix{T}(undef, n, m)
	mul!(temp, Hv, Q)
	trace += tr(temp'*temp)
	mul!(temp, Hv, (I-Q*Q')*G)
	trace += (3.0/m)*tr(temp'*temp)
	return trace/n
end

n = 101

A = randn(n, n)
A = (A+A')/2

# A = diagm((10.0 .^ collect(-50:50)).*rand([-1,1], 101))
# A = (A+A')/2

println(tr(A*A)/n)
println(eigmean_hutch(A))