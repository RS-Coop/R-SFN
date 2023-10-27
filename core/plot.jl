using Plots: plot, plot!, savefig
using BenchmarkProfiles: performance_profile, PlotsBackend
using JLD2: load
using SolverBenchmark: load_stats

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
                legend=:topright)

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
                legend=:topright)

        for solver_stats in eachrow(stats)
            label = solver_stats[:label]
            vals = solver_stats[:f_seq]
            plot!(collect(1:size(vals,1)), vals, w=3, label=label)
        end

        savefig("logs/figures/$problem.pdf")

    end

else  println("Skipping Michalewicz plots...")

end

###############################################################################

#CUTEst

if isfile("logs/data/cutest")
    
    data = load_stats("logs/data/cutest")

    labels = data["labels"]
    fvals = data["fvals"]

    performance_profile(PlotsBackend(), fvals, labels, 
                        title="CUTEst", 
                        xlabel="Within this factor of the best (log scale)",
                        ylabel="Proportion of problems")

    savefig("logs/figures/cutest-performance-profile.pdf")

else println("Skipping CUTEst plot...")

end