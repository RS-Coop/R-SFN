using Krylov: CgLanczosShaleSolver, cg_lanczos_shale!
using LinearAlgebra

#setup matrix
n = 10

A = randn(n, n)
A = (A'*A)/2

b = randn(n)

λ = [0., 1., 2.] #shifts
α = [1., 2., 10.] #scales

#krylov solver
solver = CgLanczosShaleSolver(n, n, length(λ), typeof(b))

#solve
cg_lanczos_shale!(solver, A, b, λ, α)

#compare
for i=eachindex(α)
    sol = (α[i]*A+λ[i]*I(n))\b
    println("Error: ", norm(sol-solver.x[i]))
end