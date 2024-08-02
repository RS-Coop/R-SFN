using FastGaussQuadrature: gausslaguerre, gausschebyshevt
using LinearAlgebra
using CUTEst, NLPModels
using QuasiNewton

#setup matrix
# n = 100

# α = 1e3
# λ = 1 #regularization


# h = α*randn(n).^2
# a = h .+ λ #diagonal of matrix

# A = Diagonal(inv.(sqrt.(a)))

#
nlp = CUTEstModel("GAUSS2LS")

x0 = nlp.meta.x0
n = length(x0)
g = similar(x0)
objgrad!(nlp, x0, g)
H = Matrix(hess_op(nlp, x0))

#
λ = 1e-8*norm(g)
c = sqrt(λ)

#
E = eigen(H, sortby=x->-1/abs(x))

# c = maximum(E.values)

@. E.values = inv(sqrt(E.values^2+λ))
println(E.values)
invabsH = Matrix(E)

#
N = 31 #quadrature nodes

A_gl = zeros(n, n)
# A_gc = zeros(n, n)

#gauss laguerre
nodes, weights = gausslaguerre(N, 0.0, reduced=true)

@. weights *= (2/pi)*exp(nodes)
@. nodes = c^2*nodes^2

for i=1:N
    # A_gl .+= weights[i]*Diagonal(inv.(a .+ nodes[i]))
    A_gl .+= weights[i]*inv(H*H+(nodes[i]+λ)*I)
end

A_gl *= c

println(eigen(A_gl, sortby=x->-abs(x)).values)

println("Gauss Laguerre Error: ", opnorm(invabsH-A_gl))
println(norm(A_gl*g-invabsH*g))

#gauss chebyshev
# nodes, weights = gausschebyshevt(N)

# # @. weights *= (2/pi)*sqrt(λ)
# @. weights *= (2/pi)

# for i=1:N
#     x = nodes[i]
#     # A_gc .+= weights[i]*Diagonal(inv.((1+x)*h .+ 2*λ))
#     A_gc .+= weights[i]*Diagonal(inv.((1+x)*a .+ (1-x)))
# end

# println("Gauss Chebyshev Error: ", norm(Diagonal(A)-A_gc))