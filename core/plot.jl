using Printf

using Plots
using JLD2: load
using SolverBenchmark: load_stats, profile_solvers, performance_profile
using DataFrames
using OrderedCollections: OrderedDict

include("solvers.jl")

###############################################################################
#Rosenbrock and Michalewicz

if isfile("logs/data/rosenwicz.jld2")

    for (problem, stats) in load("logs/data/rosenwicz.jld2")
        println("Plotting $problem...")

        plot(xlabel="Iteration",
                ylabel="Function Value",
                legend=:topright)

        for solver_stats in eachrow(stats)
            label = solver_stats[:label]
            vals = solver_stats[:f_seq]
            plot!(collect(1:size(vals,1)), vals, w=3, label=label)
            title!(problem)
        end

        savefig("logs/figures/$problem.pdf")

    end

else
    println("Skipping Rosenbrock and Michalewicz plots...")
end

###############################################################################
#CUTEst

include("make_meta.jl") #generate meta results

time_cost(df) = .!df.converged*Inf + df.runtime
iteration_cost(df) = .!df.converged*Inf + df.iterations
eval_cost(df) = .!df.converged*Inf + df.f_evals + df.g_evals + df.hvp_evals

costs = Dict("time" => time_cost,
            "iterations" => iteration_cost,
            "evaluations" => eval_cost)

file = "logs/data/cutest_full"

data = load_stats(file)

# Dimension thresholds
small_max  = 99
medium_max = 9999

dims = data[first(keys(data))][:,:dim]

# Build index sets
small_idx  = findall(dims .<= small_max)
medium_idx = findall((dims .> small_max) .& (dims .<= medium_max))
large_idx  = findall(dims .> medium_max)

# Helper to subset all solvers consistently
function subset_data(data, idx)
    out = OrderedDict{Symbol,DataFrame}()
    for (solver, df) in data
        out[solver] = df[idx, :]
    end
    return out
end

for key in keys(data)
    println("$key: $(sum(data[key][small_idx,:converged]))/$(length(small_idx)) small converged")
    println("$key: $(sum(data[key][medium_idx,:converged]))/$(length(medium_idx)) medium converged")
    println("$key: $(sum(data[key][large_idx,:converged]))/$(length(large_idx)) large converged")
    println("$key: $(sum(data[key].converged))/$(length(data[key].converged)) total converged")
    println()

    df = deepcopy(data[key])

    for col in names(df)
        df[!, col] = [isa(x, AbstractVector) ?
            "$(x[1] === missing ? "missing" : @sprintf("%.3e", x[1])), $(x[2] === missing ? "missing" : @sprintf("%.3e", x[2]))" : x
            for x in df[!, col]]
    end

    # Write to file
    open("logs/tables/$(key).txt", "w") do io
        show(io, "text/plain", df)
    end
end

for pair in [(:arc, :rsfn), (:arc, :rsfn_0), (:arc, :rsfn_meta)]
    data_full = OrderedDict([Symbol(labels[key]) => data[key] for key in pair])

    # Split datasets
    data_small  = subset_data(data_full, small_idx)
    data_medium = subset_data(data_full, medium_idx)
    data_large  = subset_data(data_full, large_idx)

    for (d, size) in zip([data_small, data_medium, data_full], ["small", "medium", "full"])
        for (name, cost_f) in costs
            println("Plotting $name performance profile...")

            p = performance_profile(d, cost_f, lw=3, title="Performance Profile ($(titlecase(name)))")
            Plots.pdf(p, "logs/figures/Performance-Profiles-$(titlecase(name))-$(titlecase(size))-$(string(pair[2]))")
        end
    end
end

# Do cutest small with eigen results separately

data = load_stats("logs/data/cutest_small")

for key in keys(data)
    println("$key: $(sum(data[key].converged))/$(length(data[key].converged)) small converged")

    df = deepcopy(data[key])

    for col in names(df)
        df[!, col] = [isa(x, AbstractVector) ?
            "$(x[1] === missing ? "missing" : @sprintf("%.3e", x[1])), $(x[2] === missing ? "missing" : @sprintf("%.3e", x[2]))" : x
            for x in df[!, col]]
    end

    # Write to file
    if key != :arc
        open("logs/tables/$(key).txt", "w") do io
            show(io, "text/plain", df)
        end
    end
end

data_eigen = OrderedDict([Symbol(labels[key]) => data[key] for key in keys(data)])

for (name, cost_f) in costs
    println("Plotting $name performance profile...")

    p = performance_profile(data_eigen, cost_f, lw=3, title="Performance Profile ($(titlecase(name)))")
    Plots.pdf(p, "logs/figures/Performance-Profiles-$(titlecase(name))-Small-rsfn_eigen")
end