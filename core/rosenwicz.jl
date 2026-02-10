using DifferentiationInterface
using Enzyme
using JLD2: save

include("solvers.jl")

#=
Rosenbrock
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

#=
Michalewicz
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

#=
Problems
=#

problems = Dict("Rosenbrock (100)"=>Rosenbrock(100),
                "Michalewicz (100)"=>Michalewicz(100))

max_iter = 250
max_time = Inf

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
                                    k_seq=Vector{Int}[],
                                    status=String[]) for (name,_) in problems)

#=
Benchmark
=#

println("Running $(length(problems)) problems...")

for (name, problem) in problems
    println("Starting on problem $name...")

    f = problem.f
    x0 = problem.x0

    for key in rosenbrock_solvers
        println(labels[key])
        flush(stdout)

        solver_stats = solvers[key](copy(x0), f, AutoEnzyme(), max_iter=max_iter, max_time=max_time)

        update_stats!(stats[name], solver_stats, (:label, labels[key]))
    end
end

save("logs/data/rosenwicz.jld2", stats)