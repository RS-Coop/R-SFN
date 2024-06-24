using LinearAlgebra
using IterativeSolvers: powm!
using KrylovKit: eigsolve

using CUTEst, NLPModels

prob = "SPIN2LS"

nlp = CUTEstModel(problem)
H = hess_op(nlp, x)


dim = 100
A = rand(dim, dim)
A = (A+A')/2

E1 = eigen(A, sortby=λ->-abs(λ))

# E2 = lobpcg(A, false, r)
# E2 = eigsh(A, r)
D, V, _ = eigsolve(A, rand(dim), r, :LM, krylovdim=k, tol=1e-1)

println(E1.values[1:r+1])
# println(E2.values)
println(D)


