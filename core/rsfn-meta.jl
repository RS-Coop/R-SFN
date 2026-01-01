using DataFrames
using SolverBenchmark: load_stats, save_stats

include("solvers.jl")

for size in ["small", "medium", "large", "full"]

    file = "logs/data/cutest_" * size

    if isfile(file)

        data = load_stats(file)

        df = make_df()

        for i=1:nrow(data[cutest_solvers[1]])
            best = 0
            min_time = Inf
            min_error = Inf

            for (j,solver) in enumerate(cutest_solvers)
                if solver != :arc
                    row = data[solver][i,:]

                    if row[:converged] && row[:runtime] < min_time
                        best = j
                        min_time = row[:runtime]
                    elseif best == 0 && row[:relative_error] < min_error
                        best = j
                    end
                end
            end

            push!(df, data[cutest_solvers[best]][i,:])
            df[i,:status] = String(cutest_solvers[best])

        end

        data[:rsfn_meta] = df

        save_stats(data, file, force=true)
        
    end
end