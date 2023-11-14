using JLD2: save

include("solvers/solvers.jl")

#=
Objective functions
=#

mutable struct Michalewicz{S<:AbstractVector{<:AbstractFloat}, F}
    x0::S
    f::F
end

function Michalewicz(dim::Int)
    return Michalewicz(rand(Float64, dim)*pi, michalewicz)
end

function michalewicz(x::S) where S<:AbstractVector
    res = 0.0
    m = 10
    for i in eachindex(x)
        res += sin(x[i])*(sin((i*x[i]*2)/pi))^(2*m)
    end
    return -res
end

set_1 = [:gd, :newton_a1, :newton_ahalf, :newton_ls, :sfn, :rsfn_m1, :rsfn_ls, :arc]

problems = Dict("Michalewicz (10)"=>Michalewicz(10),
                "Michalewicz (100)"=>Michalewicz(100),
                "Michalewicz (1000)"=>Michalewicz(1000))#,
                # "Michalewicz (10000)"=>Michalewicz(10000))

itmax = 250
time_limit = Inf

#=
Benchmark
=#

stats = Dict(name => DataFrame(label=String[],
                                    converged=Bool[],
                                    iterations=Int[],
                                    hvp_evals=Int[],
                                    run_time=Float64[],
                                    f_seq=AbstractVector[],
                                    g_seq=AbstractVector[]) for (name,_) in problems)

#dimension
println("Running $(length(problems)) Michalewicz problems...")

for (name, problem) in problems
    println("Starting on problem $name...")

    f = problem.f
    x0 = problem.x0

    for key in set_1
        println(labels[key])

        solver_stats = solvers[key](copy(x0), f, itmax=itmax, time_limit=time_limit)

        update_stats!(stats[name], solver_stats, :label, labels[key])
    end
end

#krylov order
println("Starting on Krylov problems...")

krylov_orders = [10, 50, 100, 200]

problem = Michalewicz(100)

f = problem.f
x0 = problem.x0

for key in sfn_solvers
    name = "Michalewicz (Krylov) ($(labels[key]))"

    stats[name] = DataFrame(label=String[],
                                converged=Bool[],
                                iterations=Int[],
                                hvp_evals=Int[],
                                run_time=Float64[],
                                f_seq=AbstractVector[],
                                g_seq=AbstractVector[])

    for r in krylov_orders
        solver_stats = solvers[key](copy(x0), f, itmax=itmax, time_limit=time_limit, krylov_order=r)

        update_stats!(stats[name], solver_stats, :label, "r=$r")
    end
end

#quad order
println("Starting on quadrature order problems...")

quad_orders = [10, 50, 100, 150]

problem = Michalewicz(100)

f = problem.f
x0 = problem.x0

for key in sfn_solvers
    name = "Michalewicz (Quadrature) ($(labels[key]))"

    stats[name] = DataFrame(label=String[],
                                converged=Bool[],
                                iterations=Int[],
                                hvp_evals=Int[],
                                run_time=Float64[],
                                f_seq=AbstractVector[],
                                g_seq=AbstractVector[])

    for N in quad_orders
        solver_stats = solvers[key](copy(x0), f, itmax=itmax, time_limit=time_limit, quad_order=N)

        update_stats!(stats[name], solver_stats, :label, "N=$N")
    end
end

#save
save("logs/data/michalewicz.jld2", stats)