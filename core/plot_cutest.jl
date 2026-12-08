using Printf
using Plots
using SolverBenchmark: load_stats, performance_profile, profile_solvers
using DataFrames
using OrderedCollections: OrderedDict

include("solvers.jl")

###############################################################################

function solved(df; tol=1e-3)
    f0 = first.(df.function_values)
    f_fin = last.(df.function_values)
    f_best = df.minimum
    return df.converged .& ((f0 .- f_fin) .>= (1 - tol) .* (f0 .- f_best))
end

penalize(cost, ok) = ifelse.(ok, float.(cost), Inf)

time_cost(df; tol=1e-3) = penalize(df.runtime, solved(df; tol))
iteration_cost(df; tol=1e-3) = penalize(df.iterations, solved(df; tol))
# eval_cost(df; tol=1e-3) = penalize(df.function_evals .+ 2*df.gradient_evals .+ 2*df.hessian_evals, solved(df; tol))
# eval_cost(df; tol=1e-3) = penalize(df.gradient_evals .+ 2*df.hessian_evals, solved(df; tol))
eval_cost(df; tol=1e-3) = penalize(df.hessian_evals, solved(df; tol))

# time_cost(df) = .!df.converged*Inf + df.runtime
# iteration_cost(df) = .!df.converged*Inf + df.iterations
# eval_cost(df) = .!df.converged*Inf + df.function_evals + df.gradient_evals + df.hessian_evals
# solution_cost(df) = df.error

costs = Dict("time" => time_cost,
            "iterations" => iteration_cost,
            "evaluations" => eval_cost)
            # "solution" => solution_cost)

fmt(v) = v === missing ? "missing" : @sprintf("%.3e", v)

function fmt_ends(x)
    isempty(x)      && return "missing"
    length(x) == 1  && return fmt(x[1])
    return "$(fmt(first(x))) ... $(fmt(last(x)))"
end

###############################################################################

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
        df[!, col] = [isa(x, AbstractVector) ? fmt_ends(x) : x for x in df[!, col]]
    end

    # Write to file
    open("logs/tables/$(key).txt", "w") do io
        show(io, "text/plain", df)
    end
end

data_full = OrderedDict([Symbol(labels[key]) => data[key] for key in (:arc, :rsfn, :rsfn_ceil)])

# Split datasets
data_small  = subset_data(data_full, small_idx)
data_medium = subset_data(data_full, medium_idx)
data_large  = subset_data(data_full, large_idx)

for (d, size) in zip([data_small, data_medium, data_large, data_full], ["small", "medium", "large", "full"])
    for (name, cost_f) in costs
        println("Plotting $name performance profile...")

        p = performance_profile(d, cost_f, lw=3,
                                title="Performance Profile ($(titlecase(name)))",
                                xlabel="Within this factor of the best",
                                ylabel="Proportion of problems")
        Plots.pdf(p, "logs/figures/Performance-Profiles-$(titlecase(name))-$(titlecase(size))")
    end
end

# Do cutest small with eigen results separately

data = load_stats("logs/data/cutest_small")

for key in keys(data)
    println("$key: $(sum(data[key].converged))/$(length(data[key].converged)) small converged")

    df = deepcopy(data[key])

    for col in names(df)
        df[!, col] = [isa(x, AbstractVector) ? fmt_ends(x) : x for x in df[!, col]]
    end

    # Write to file
    if key != :arc
        open("logs/tables/$(key).txt", "w") do io
            show(io, "text/plain", df)
        end
    end
end

data_eigen = OrderedDict([Symbol(labels[key]) => data[key] for key in (:rsfn_eigen, :rsfn_eigen_nopert)])

for (name, cost_f) in costs
    println("Plotting $name performance profile...")

    p = performance_profile(data_eigen, cost_f, lw=3,
                            title="Performance Profile ($(titlecase(name)))",
                            xlabel="Within this factor of the best",
                            ylabel="Proportion of problems")
    Plots.pdf(p, "logs/figures/Performance-Profiles-$(titlecase(name))-Small-rsfn_eigen")
end
