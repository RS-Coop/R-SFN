using JLD2: save

include("solvers/solvers.jl")

#=
Objective functions
=#

mutable struct Rosenbrock{S<:AbstractVector{<:AbstractFloat}, F}
    x0::S
    f::F
end

function Rosenbrock(dim::Int)
    return Rosenbrock(zeros(dim), rosenbrock)
end

function rosenbrock(x::S) where S<:AbstractVector
    res = 0.0
    for i = 1:size(x,1)-1
        res += 100*(x[i+1]-x[i]^2)^2 + (1-x[i])^2
    end
    return res
end

problems = Dict("Rosenbrock (10)"=>Rosenbrock(10),
                "Rosenbrock (100)"=>Rosenbrock(100),
                "Rosenbrock (1000)"=>Rosenbrock(1000),
                "Rosenbrock (10000)"=>Rosenbrock(10000))

itmax = 100

#=
Benchmark
=#

stats = Dict(name => DataFrame(label=String[],
                                    converged=Bool[],
                                    iterations=Int[],
                                    hvp_evals=Int[],
                                    f_seq=AbstractVector[],
                                    g_seq=AbstractVector[]) for (name,_) in problems)

#dimension
println("Running $(length(problems)) Rosenbrock problems...")

for (name, problem) in problems
    println("Starting on problem $name...")

    f = problem.f
    x0 = problem.x0

    for (key, solver) in solvers
        solver_stats = solver(copy(x0), f, itmax)

        update_stats!(stats[name], solver_stats, :label, labels[key])
    end
end

#krylov order
println("Starting on Krylov problem...")

name = "Rosenbrock (Krylov)"

stats[name] = DataFrame(label=String[],
                        converged=Bool[],
                        iterations=Int[],
                        hvp_evals=Int[],
                        f_seq=AbstractVector[],
                        g_seq=AbstractVector[])

krylov_orders = [10, 100, 1000, 2000]

problem = Rosenbrock(1000)

for r in krylov_orders

    f = problem.f
    x0 = problem.x0

    for (key, solver) in sfn_solvers
        solver_stats = solver(copy(x0), f, itmax, krylov_order=r)

        update_stats!(stats[name], solver_stats, :label, sfn_labels[key])
    end
end

#quad order
println("Starting on quadrature order problem...")

name = "Rosenbrock (Quadrature Order)"

stats[name] = DataFrame(label=String[],
                        converged=Bool[],
                        iterations=Int[],
                        hvp_evals=Int[],
                        f_seq=AbstractVector[],
                        g_seq=AbstractVector[])

quadrature_orders = [10, 50, 100, 200]

problem = Rosenbrock(1000)

for N in quadrature_orders

    f = problem.f
    x0 = problem.x0

    for (key, solver) in sfn_solvers
        solver_stats = solver(copy(x0), f, itmax, quad_order=N)

        update_stats!(stats[name], solver_stats, :label, sfn_labels[key])
    end
end

#save
save("logs/data/rosenbrock.jld2", stats)