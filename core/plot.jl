using Plots
# using BenchmarkProfiles: profile_solvers, PlotsBackend
using JLD2: load
using SolverBenchmark: load_stats, profile_solvers, performance_profile
using DataFrames

include("solvers/solvers.jl")

###############################################################################

#Logistic regression

# try
#     data = load("logs/data/efficiency_data.jld2")

#     labels = data["labels"]
#     features = data["features"]
#     t_arr = data["time"]
#     m_arr = data["memory"]

#     ticks = [10^i for i=0:5]

#     #Plot time
#     plot(features, t_arr,
#         xlabel="Problem Dimension",
#         ylabel="Execution Time (ms)",
#         w=3,
#         label=reshape(labels, 1, size(labels,1)),
#         legend=:bottomright,
#         yaxis=:log,
#         yticks=ticks)
#     savefig("logs/figures/newton-variants-time.pdf")

#     #Plot memory
#     plot(features, m_arr,
#         xlabel="Problem Dimension",
#         ylabel="Memory Usage (MiB)",
#         w=3,
#         label=reshape(labels, 1, size(labels,1)),
#         legend=:bottomright,
#         yaxis=:log,
#         yticks=ticks)
#     savefig("logs/figures/newton-variants-memory.pdf")
# catch e
#     println("Skipping efficiency plot...")
# end

###############################################################################

#Rosenbrock

if isfile("logs/data/rosenbrock.jld2")

    data = load("logs/data/rosenbrock.jld2")

    for (problem, stats) in data
        println("Plotting $problem...")

        plot(xlabel="Iteration",
                ylabel="Function Value",
                yaxis=:log,
                legend=:bottomleft)

        for solver_stats in eachrow(stats)
            label = solver_stats[:label]
            vals = solver_stats[:f_seq]
            plot!(collect(1:size(vals,1)), vals, w=3, label=label)
        end

        savefig("logs/figures/$problem.pdf")

    end

else  println("Skipping Rosenbrock plots...")

end

###############################################################################

#Michalewicz

if isfile("logs/data/michalewicz.jld2")

    data = load("logs/data/michalewicz.jld2")

    for (problem, stats) in data
        println("Plotting $problem...")

        plot(xlabel="Iteration",
                ylabel="Function Value",
                # yaxis=:log,
                legend=true)

        for (i,solver_stats) in enumerate(eachrow(stats))
            label = solver_stats[:label]
            vals = solver_stats[:f_seq]
            plot!(collect(1:size(vals,1)), vals, w=3, label=label, color=i+1)
        end

        savefig("logs/figures/$problem.pdf")

    end

else  println("Skipping Michalewicz plots...")

end

###############################################################################

#CUTEst small

if isfile("logs/data/cutest_small")
    
    data = load_stats("logs/data/cutest_small")

    for key in keys(data)
        println("$key: $(sum(data[key].converged))/$(length(data[key].converged)) total converged")

        open("logs/tables/$(key)-small.txt", "w") do io show(io, "text/plain", data[key]) end
    end

    time_cost(df) = .!df.converged*Inf + df.run_time
    it_cost(df) = .!df.converged*Inf + df.iterations
    eval_cost(df) = .!df.converged*Inf + df.f_evals + df.hvp_evals
    solution_cost(df) = df.relative_error

    # function solution_cost(df)
    #     f_seq = [df.f_seq[i][end] for i=1:286]

    #     return abs.(f_seq .- df.min)./df.min
    # end

    costs = [time_cost, it_cost, eval_cost, solution_cost]
    cost_names = ["time", "iterations", "evals", "solution"]

    for i in eachindex(costs)
        println("Plotting $(cost_names[i]) performance profile...")

        p = performance_profile(data, costs[i])
        Plots.pdf(p, "logs/figures/performance-profiles-$(cost_names[i])-small")
    end

else 
    println("Skipping CUTEst plot...")

end

###############################################################################

#CUTEst medium

if isfile("logs/data/cutest_medium")
    
    data = load_stats("logs/data/cutest_medium")

    for key in keys(data)
        println("$key: $(sum(data[key].converged))/$(length(data[key].converged)) total converged")

        open("logs/tables/$(key)-medium.txt", "w") do io show(io, "text/plain", data[key]) end
    end

    time_cost(df) = .!df.converged*Inf + df.run_time
    it_cost(df) = .!df.converged*Inf + df.iterations
    eval_cost(df) = .!df.converged*Inf + df.f_evals + df.hvp_evals
    solution_cost(df) = df.relative_error

    # function solution_cost(df)
    #     f_seq = [df.f_seq[i][end] for i=1:286]

    #     return abs.(f_seq .- df.min)./df.min
    # end

    costs = [time_cost, it_cost, eval_cost, solution_cost]
    cost_names = ["time", "iterations", "evals", "solution"]

    for i in eachindex(costs)
        println("Plotting $(cost_names[i]) performance profile...")

        p = performance_profile(data, costs[i])
        Plots.pdf(p, "logs/figures/performance-profiles-$(cost_names[i])-medium")
    end

else 
    println("Skipping CUTEst plot...")

end

###############################################################################

#CUTEst large

if isfile("logs/data/cutest_large")
    
    data = load_stats("logs/data/cutest_large")

    for key in keys(data)
        println("$key: $(sum(data[key].converged))/$(length(data[key].converged)) total converged")

        open("logs/tables/$(key)-large.txt", "w") do io show(io, "text/plain", data[key]) end
    end

    time_cost(df) = .!df.converged*Inf + df.run_time
    it_cost(df) = .!df.converged*Inf + df.iterations
    eval_cost(df) = .!df.converged*Inf + df.f_evals + df.hvp_evals
    solution_cost(df) = df.relative_error

    # function solution_cost(df)
    #     f_seq = [df.f_seq[i][end] for i=1:286]

    #     return abs.(f_seq .- df.min)./df.min
    # end

    costs = [time_cost, it_cost, eval_cost, solution_cost]
    cost_names = ["time", "iterations", "evals", "solution"]

    for i in eachindex(costs)
        println("Plotting $(cost_names[i]) performance profile...")

        p = performance_profile(data, costs[i])
        Plots.pdf(p, "logs/figures/performance-profiles-$(cost_names[i])-large")
    end

else 
    println("Skipping CUTEst plot...")

end

###############################################################################

#CUTEst full

if isfile("logs/data/cutest_full")
    
    data = load_stats("logs/data/cutest_full")

    for key in keys(data)
        println("$key: $(sum(data[key].converged))/$(length(data[key].converged)) total converged")

        open("logs/tables/$(key)-full.txt", "w") do io show(io, "text/plain", data[key]) end
    end

    time_cost(df) = .!df.converged*Inf + df.run_time
    it_cost(df) = .!df.converged*Inf + df.iterations
    eval_cost(df) = .!df.converged*Inf + df.f_evals + df.hvp_evals
    solution_cost(df) = df.relative_error

    # function solution_cost(df)
    #     f_seq = [df.f_seq[i][end] for i=1:286]

    #     return abs.(f_seq .- df.min)./df.min
    # end

    costs = [time_cost, it_cost, eval_cost, solution_cost]
    cost_names = ["time", "iterations", "evals", "solution"]

    data_ = Dict([Symbol(labels[key]) => data[key] for key in keys(data)])

    for i in eachindex(costs)
        println("Plotting $(cost_names[i]) performance profile...")

        p = performance_profile(data_, costs[i], lw=3)
        Plots.pdf(p, "logs/figures/performance-profiles-$(cost_names[i])-full")
    end

else 
    println("Skipping CUTEst plot...")

end