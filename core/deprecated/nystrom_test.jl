using LinearAlgebra
using StatsBase: sample
using IterativeSolvers: lobpcg
using Krylov: hermitian_lanczos
using KrylovKit: eigsolve

function NID(A, r, k)
    n = size(A, 1)
    Ω = (1/sqrt(n))*randn(n, k) #Guassian test matrix

    C = A*Ω #sketch
    W = Ω'*C #sketch
    Λ, V = eigen(Hermitian(W), sortby=λ->-abs(λ)) #eigendecomposition
    V, Λ = V[:,1:r], Λ[1:r]

    Wr = V*Diagonal(inv.(Λ))*V'

    Q, R = qr(C)
    Σ, U = eigen(Hermitian(R*Wr*R'), sortby=λ->-abs(λ))
    Σ, U = Σ[1:r], U[:,1:r]

    U1 = Q*U

    return Eigen(Σ, U1), C, Wr
end

# A = diagm((10.0 .^ collect(-10:0)).*sample([-1,1], 11))
# # A = (A+A')/2

# r = 4
# k = Int(ceil(log(r)*r))

# E1 = eigen(A, sortby=λ->-abs(λ))
# E2, C, Wr = NID(A, r, k)
# # E3 = NystromSketch(A*A, r, k)

# println(E1.values[1:r+1])
# println(E2.values)
# println(norm(A-C*Wr*C'))
# # println('\n')
# # println(diag(E3.Λ))
# # println(norm(A*A-E3.U*E3.Λ*E3.U'))

##
function eigsh(A, r)
    k = 2*r
    _, _, T = hermitian_lanczos(A, randn(size(A, 1)), k)
    
    return eigen(Matrix(T[1:k,:]), sortby=λ->-abs(λ))
end

# A = diagm((10.0 .^ collect(-10:0)).*sample([-1,1], 11))

dim = 100
A = rand(dim, dim)
A = (A+A')/2

r = Int(ceil(sqrt(dim)))
k = Int(ceil(r*log(r)))

E1 = eigen(A, sortby=λ->-abs(λ))

# E2 = lobpcg(A, false, r)
# E2 = eigsh(A, r)
D, V, _ = eigsolve(A, rand(dim), r, :LM, krylovdim=k, tol=1e-1)

println(E1.values[1:r+1])
# println(E2.values)
println(D)


