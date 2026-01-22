using Printf

using Plots
using JLD2: load
using SolverBenchmark: load_stats, profile_solvers, performance_profile
using DataFrames

include("solvers.jl")

###############################################################################
#Rosenbrock

if isfile("logs/data/rosenbrock.jld2")

    for (problem, stats) in load("logs/data/rosenbrock.jld2")
        println("Plotting $problem...")

        plot(xlabel="Iteration",
                ylabel="Function Value",
                yaxis=:log,
                legend=:bottomleft)

        for solver_stats in eachrow(stats)
            label = solver_stats[:label]
            vals = solver_stats[:f_seq]
            plot!(collect(1:size(vals,1)), vals, w=3, label=label)
            title!(problem)
        end

        savefig("logs/figures/$problem.pdf")

    end

else
    println("Skipping Rosenbrock plots...")
end

###############################################################################
#Michalewicz

if isfile("logs/data/michalewicz.jld2")

  for (problem, stats) in load("logs/data/michalewicz.jld2")
        println("Plotting $problem...")

        plot(xlabel="Iteration",
                ylabel="Function Value",
                # yaxis=:log,
                legend=:topright)

        for (i,solver_stats) in enumerate(eachrow(stats))
            label = solver_stats[:label]
            vals = solver_stats[:f_seq]
            plot!(collect(1:size(vals,1)), vals, w=3, label=label)
            title!(problem)
        end

        savefig("logs/figures/$problem.pdf")

    end

else
    println("Skipping Michalewicz plots...")
end

###############################################################################
#CUTEst

# include("make_cutoffs.jl") #generate other cutest files based on problem dimensions
include("make_meta.jl") #generate meta results

time_cost(df) = .!df.converged*Inf + df.runtime
iteration_cost(df) = .!df.converged*Inf + df.iterations
eval_cost(df) = .!df.converged*Inf + df.f_evals + df.g_evals + df.hvp_evals
solution_cost(df) = df.relative_error

costs = Dict("time" => time_cost,
            "iterations" => iteration_cost,
            "evaluations" => eval_cost,
            "solution" => solution_cost)

for size in ["small", "medium", "large", "full"]

    file = "logs/data/cutest_" * size

    if isfile(file)
        
        data = load_stats(file)

        for key in keys(data)
            println("$key: $(sum(data[key].converged))/$(length(data[key].converged)) total converged")

            df = deepcopy(data[key])

            for col in names(df)
                df[!, col] = [isa(x, AbstractVector) ?
                    "$(x[1] === missing ? "missing" : @sprintf("%.3e", x[1])), $(x[2] === missing ? "missing" : @sprintf("%.3e", x[2]))" : x
                    for x in df[!, col]]
            end

            # Write to file
            open("logs/tables/$(key)-$size.txt", "w") do io
                show(io, "text/plain", df)
            end
        end

        # data_ = Dict([Symbol(labels[key]) => data[key] for key in keys(data)])
        # data_ = Dict([Symbol(labels[key]) => data[key] for key in [:arc, :rsfn_meta, :rsfn_M_adaptive, :rsfn_adaptive]])
        data_ = Dict([Symbol(labels[key]) => data[key] for key in [:arc, :rsfn_meta, :rsfn_M_adaptive, :rsfn_adaptive]])

        for (name, cost_f) in costs
            println("Plotting $name performance profile...")

            p = performance_profile(data_, cost_f, lw=3, title="Performance Profile ($(titlecase(name)))")
            Plots.pdf(p, "logs/figures/Performance-Profiles-$(titlecase(name))-$(titlecase(size))")
        end

    else 
        println("Skipping CUTEst plot...")
    end

end