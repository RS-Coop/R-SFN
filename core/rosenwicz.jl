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

problems = Dict("Rosenbrock (100)" => Rosenbrock(100),
                "Michalewicz (100)" => Michalewicz(100))

max_iter = 200
max_time = Inf

stats = Dict(name => make_df() for (name,_) in problems)

#=
Benchmark
=#

println("Running $(length(problems)) problems...")

for (name, problem) in problems
    println("Starting on problem $name...")

    f = problem.f
    x0 = problem.x0

    for key in rosenwicz_solvers
        println(labels[key])
        flush(stdout)

        solver_stats = solvers[key](copy(x0), f, AutoEnzyme(), max_iter=max_iter, max_time=max_time, history=true)

        update_stats!(stats[name], solver_stats, (:dim, length(x0)), (:label, labels[key]), (:relative_error, 0.))
    end
end

save("logs/data/rosenwicz.jld2", stats)