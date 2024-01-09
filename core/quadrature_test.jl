using FastGaussQuadrature: gausslaguerre, gausschebyshevt
using LinearAlgebra

#setup matrix
n = 100

α = 1e3
λ = 1 #regularization


h = α*randn(n).^2
a = h .+ λ #diagonal of matrix

A = Diagonal(inv.(sqrt.(a)))

N = 60 #quadrature nodes

A_gl = zeros(n, n)
A_gc = zeros(n, n)

#gauss laguerre
nodes, weights = gausslaguerre(N, 0.0, reduced=true)

@. weights *= (2/pi)*exp(nodes)
@. nodes = nodes^2

for i=1:N
    A_gl .+= weights[i]*Diagonal(inv.(a .+ nodes[i]))
end

println("Gauss Laguerre Error: ", norm(Diagonal(A)-A_gl))

#gauss chebyshev
nodes, weights = gausschebyshevt(N)

# @. weights *= (2/pi)*sqrt(λ)
@. weights *= (2/pi)

for i=1:N
    x = nodes[i]
    # A_gc .+= weights[i]*Diagonal(inv.((1+x)*h .+ 2*λ))
    A_gc .+= weights[i]*Diagonal(inv.((1+x)*a .+ (1-x)))
end

println("Gauss Chebyshev Error: ", norm(Diagonal(A)-A_gc))