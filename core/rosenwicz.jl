using DifferentiationInterface
using Enzyme
using StatsBase
using Plots
using Random

include("solvers.jl")

###############################################################################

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
        res += sin(x[i])*(sin((i*x[i]^2)/pi))^(2*m)
    end
    return -res
end

###############################################################################

max_iter = 300
max_time = Inf

Random.seed!(84120482)

###############################################################################

println("Rosenbrock...")

problem = Rosenbrock(100)
f = problem.f
x0 = problem.x0

plt = plot(title="Rosenbrock (100)",
            xlabel="Iteration",
            ylabel="Function Value",
            legend=:topright)

for key in rosenwicz_solvers
    println(labels[key])

    solver_stats = solvers[key](copy(x0), f, AutoEnzyme(), max_iter=max_iter, max_time=max_time, history=true)

    display(solver_stats)
    println()

    plot!(plt, solver_stats.function_values, w=3, label=labels[key])
end

savefig("logs/figures/Rosenbrock.pdf")

###############################################################################

println("Michalewicz...")

num_samples = 50

problem = Michalewicz(100)
f = problem.f
x0 = problem.x0

plt = plot(title="Michalewicz (100)",
            xlabel="Iteration",
            ylabel="Function Value",
            legend=false)

for key in rosenwicz_solvers
    println(labels[key])

    runs = Vector{Vector{Float64}}(undef, num_samples)

    for i=1:num_samples
        x = rand(Float64, length(x0))*pi

        solver_stats = solvers[key](x, f, AutoEnzyme(), max_iter=max_iter, max_time=max_time, history=true)

        println(solver_stats.converged)

        runs[i] = solver_stats.function_values
    end

    m = maximum(length, runs)
    F = Matrix{Float64}(undef, m, num_samples)

    for (i, r) in enumerate(runs)
        k = min(length(r), m)

        F[:,i] .= r[k]
        F[1:k,i] .= r[1:k]
    end

    q1  = [quantile(view(F, k, :), 0.25) for k in 1:m]
    med = [quantile(view(F, k, :), 0.50) for k in 1:m]
    q3  = [quantile(view(F, k, :), 0.75) for k in 1:m]

    lower = med .- q1
    upper = q3 .- med

    plot!(plt, med, ribbon=(lower, upper), w=3, fillalpha=0.2, label=labels[key])
end

savefig("logs/figures/Michalewicz.pdf")
