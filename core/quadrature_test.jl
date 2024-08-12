using FastGaussQuadrature: gausslaguerre, gausschebyshevt
using LinearAlgebra
using CUTEst, NLPModels
using QuasiNewton
using Statistics

#setup matrix
# n = 100

# α = 1e3
# λ = 1 #regularization


# h = α*randn(n).^2
# a = h .+ λ #diagonal of matrix

# A = Diagonal(inv.(sqrt.(a)))

#
# nlp = CUTEstModel("GAUSS2LS")
# nlp = CUTEstModel("KIRBY2LS")
nlp = CUTEstModel("VIBRBEAM")

x0 = nlp.meta.x0
n = length(x0)
g = similar(x0)
objgrad!(nlp, x0, g)
H = Matrix(hess_op(nlp, x0))

#
M = 1.0
λ = M*norm(g)

#
E = eigen(H, sortby=x->-1/abs(x))

c = maximum(E.values)
β = mean(E.values.^2)
# β = median(E.values.^2)

println(E.values)
@. E.values = inv(sqrt(E.values^2+λ))
println(E.values)
invabsH = Matrix(E)

#
N = 61 #quadrature nodes

A_gl = zeros(n, n)
A_gc = zeros(n, n)

#gauss laguerre
gl_nodes, gl_weights = gausslaguerre(N, 0.0, reduced=true)

@. gl_weights *= (2/pi)*exp(gl_nodes)
@. gl_nodes = c^2*gl_nodes^2

#gauss chebyshev
gc_nodes, gc_weights = gausschebyshevt(N)

@. gc_weights *= 2/pi

shifts = (λ-β) .* gc_nodes .+ (λ+β)
scales = gc_nodes .+ 1

for i=1:N
    A_gl .+= gl_weights[i].*inv(H*H+(gl_nodes[i]+λ)*I)
    A_gc .+= gc_weights[i]*inv(scales[i]*H*H+shifts[i]*I)
end

A_gl .*= c
A_gc .*= sqrt(β)

println(eigen(A_gl, sortby=x->-abs(x)).values)
println(eigen(A_gc, sortby=x->-abs(x)).values)

println('\n')

println("Laguerre Matrix Error: ", norm(A_gl - invabsH))
println("Chebyshev Matrix Error: ", norm(A_gc - invabsH))

println('\n')

println("Laguerre Vector Error: ", norm(A_gl*g - invabsH*g))
println("Chebyshev Vector Error: ", norm(A_gc*g - invabsH*g))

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