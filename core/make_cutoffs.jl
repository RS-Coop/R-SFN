using DataFrames
using SolverBenchmark: load_stats, save_stats

full_file = "logs/data/cutest_full"

full_data = load_stats(full_file)

# Dimension thresholds
small_max  = 100
medium_max = 10000

dims = full_data[first(keys(full_data))][:, :dim]

# Build index sets
small_idx  = findall(dims .<= small_max)
medium_idx = findall((dims .> small_max) .& (dims .<= medium_max))
large_idx  = findall(dims .> medium_max)

# Helper to subset all solvers consistently
function subset_data(data, idx)
    out = Dict{Symbol,DataFrame}()
    for (solver, df) in data
        out[solver] = df[idx, :]
    end
    return out
end

# Split datasets
data_small  = subset_data(full_data, small_idx)
data_medium = subset_data(full_data, medium_idx)
data_large  = subset_data(full_data, large_idx)

# Save
save_stats(data_small,  "logs/data/cutest_small",  force=true)
save_stats(data_medium, "logs/data/cutest_medium", force=true)
save_stats(data_large,  "logs/data/cutest_large",  force=true)
