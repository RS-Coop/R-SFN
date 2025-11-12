using DifferentiationInterface
using Enzyme
using JLD2: save

include("solvers.jl")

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

problems = Dict("Michalewicz (10)"=>Michalewicz(10),
                "Michalewicz (100)"=>Michalewicz(100))

max_iter = 250
max_time = Inf

#=
Benchmark
=#

stats = Dict(name => DataFrame(label=String[],
                                    converged=Bool[],
                                    iterations=Int[],
                                    f_evals=Int[],
                                    g_evals=Int[],
                                    hvp_evals=Int[],
                                    runtime=Float64[],
                                    f_seq=Vector{Float64}[],
                                    g_seq=Vector{Float64}[],
                                    r_seq=Vector{Float64}[],
                                    λ_seq=Vector{Float64}[],
                                    krylov_iterations=Vector{Float64}[],
                                    status=String[]) for (name,_) in problems)

#dimension
println("Running $(length(problems)) Michalewicz problems...")

for (name, problem) in problems
    println("Starting on problem $name...")

    f = problem.f
    x0 = problem.x0

    for key in michalewicz_solvers
        println(labels[key])
        flush(stdout)

        solver_stats = solvers[key](copy(x0), f, AutoEnzyme(), max_iter=max_iter, max_time=max_time)

        update_stats!(stats[name], solver_stats, (:label, labels[key]))
    end
end

# #krylov order
# println("Starting on Krylov problems...")
# flush(stdout)

# krylov_orders = [10, 20, 50, 100]

# problem = Michalewicz(100)

# f = problem.f
# x0 = problem.x0

# name = "Michalewicz (Krylov)"

# stats[name] = DataFrame(label=String[],
#                             converged=Bool[],
#                             iterations=Int[],
#                             f_evals=Int[],
#                             g_evals=Int[],
#                             hvp_evals=Int[],
#                             runtime=Float64[],
#                             f_seq=Vector{Float64}[],
#                             g_seq=Vector{Float64}[],
#                             krylov_iterations=Vector{Float64}[],
#                             status=String[])

# for r in krylov_orders
#     solver_stats = solvers[:rsfn_ls](copy(x0), f, max_iter=max_iter, max_time=max_time, krylov_order=r)

#     update_stats!(stats[name], solver_stats, (:label, "r=$r"))
# end

# #quad order
# println("Starting on quadrature order problems...")
# flush(stdout)

# quad_orders = [10, 50, 100, 150]

# problem = Michalewicz(100)

# f = problem.f
# x0 = problem.x0

# name = "Michalewicz (Quadrature)"

# stats[name] = DataFrame(label=String[],
#                             converged=Bool[],
#                             iterations=Int[],
#                             f_evals=Int[],
#                             g_evals=Int[],
#                             hvp_evals=Int[],
#                             runtime=Float64[],
#                             f_seq=Vector{Float64}[],
#                             g_seq=Vector{Float64}[],
#                             krylov_iterations=Vector{Float64}[],
#                             status=String[])

# for N in quad_orders
#     solver_stats = solvers[:rsfn_ls](copy(x0), f, max_iter=max_iter, max_time=max_time, quad_order=N)

#     update_stats!(stats[name], solver_stats, (:label, "N=$N"))
# end

#save
save("logs/data/michalewicz.jld2", stats)