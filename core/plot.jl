using Plots
using BenchmarkProfiles: performance_profile, PlotsBackend
using JLD2: load

###############################################################################

#Logistic regression

try
    data = load("logs/data/efficiency_data.jld2")

    labels = data["labels"]
    features = data["features"]
    t_arr = data["time"]
    m_arr = data["memory"]

    ticks = [10^i for i=0:5]

    #Plot time
    plot(features, t_arr,
        xlabel="Problem Dimension",
        ylabel="Execution Time (ms)",
        w=3,
        label=reshape(labels, 1, size(labels,1)),
        legend=:bottomright,
        yaxis=:log,
        yticks=ticks)
    savefig("logs/figures/newton-variants-time.pdf")

    #Plot memory
    plot(features, m_arr,
        xlabel="Problem Dimension",
        ylabel="Memory Usage (MiB)",
        w=3,
        label=reshape(labels, 1, size(labels,1)),
        legend=:bottomright,
        yaxis=:log,
        yticks=ticks)
    savefig("logs/figures/newton-variants-memory.pdf")
catch e
    println("Skipping efficiency plot...")
end

###############################################################################

#Rosenbrock

try
    data = load("logs/data/rosenbrock_d10.jld2")

    labels = data["labels"]

    plot(xlabel="Iteration",
            ylabel="Function Value",
            yaxis=:log,
            legend=:topright)

    for label in labels
        vals = data[label]
        plot!(collect(1:size(vals,1)), vals, w=3, label=label)
    end

    savefig("logs/figures/convergence-rosenbrock_d10.pdf")
catch e
    println("Skipping Rosenbrock plot 1...")
end

try
    data = load("logs/data/rosenbrock_d100.jld2")

    labels = data["labels"]

    plot(xlabel="Iteration",
            ylabel="Function Value",
            yaxis=:log,
            legend=:bottomleft)

    for label in labels
        vals = data[label]
        plot!(collect(1:size(vals,1)), vals, w=3, label=label)
    end

    savefig("logs/figures/convergence-rosenbrock_d100.pdf")
catch e
    println("Skipping Rosenbrock plot 2...")
end

###############################################################################

#Michalewicz

try
    data = load("logs/data/michalewicz_d10.jld2")

    labels = data["labels"]

    plot(xlabel="Iteration",
            ylabel="Function Value",
            legend=:topright)

    for label in labels
        vals = data[label]
        plot!(collect(1:size(vals,1)), vals, w=3, label=label)
    end

    savefig("logs/figures/convergence-michalewicz_d10.pdf")
catch e
    println("Skipping Michalewicz plot 1...")
end

try
    data = load("logs/data/michalewicz_d100.jld2")

    labels = data["labels"]

    plot(xlabel="Iteration",
            ylabel="Function Value",
            legend=:bottomleft)

    for label in labels
        vals = data[label]
        plot!(collect(1:size(vals,1)), vals, w=3, label=label)
    end

    savefig("logs/figures/convergence-michalewicz_d100.pdf")
catch e
    println("Skipping Michalewicz plot 2...")
end

###############################################################################

#CUTEst

try
    data = load("logs/data/cutest.jld2")

    labels = data["labels"]
    fvals = data["fvals"]

    performance_profile(PlotsBackend(), fvals, labels, 
                        title="CUTEst", 
                        xlabel="Within this factor of the best (log scale)",
                        ylabel="Proportion of problems")

    savefig("logs/figures/cutest-performance-profile.pdf")
catch e
    println("Skipping CUTEst plot...")
end