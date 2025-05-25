using Krylov: CgLanczosShaleSolver, cg_lanczos_shale!
using LinearAlgebra
using Random: seed!

#setup matrix
n = 10

seed!(12784953)

A = Diagonal(abs.(randn(n)))

# A[1] *= 1e10

A2 = A*A

b = randn(n)

λ = [0., 1., 2.] #shifts
α = [1., 2., 10.] #scales

#krylov solver
solver = CgLanczosShaleSolver(n, n, length(λ), typeof(b))

#solve
cg_lanczos_shale!(solver, A, b, λ, α)
# cg_lanczos_shale!(solver, A2, b, λ, α)

println(solver.stats.solved, " ", solver.stats.status)

#compare
for i=eachindex(α)
    sol = (α[i]*A2+λ[i]*I(n))\b
    println("Error: ", norm(sol-solver.x[i]))
    println(norm(solver.x[i]))
end