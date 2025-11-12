using DataFrames
using SolverBenchmark: load_stats, save_stats

solvers = [:sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive, :rsfn_M_fixed, :rsfn_M_adaptive, :rsfn_fixed_backtrack, :rsfn_adaptive_backtrack, :rsfn_M_fixed_backtrack, :rsfn_M_adaptive_backtrack]

for size in ["small", "medium", "large", "full"]

    file = "logs/data/cutest_" * size

    if isfile(file)

        data = load_stats(file)

        df = DataFrame(label=String[],
                        dim=Int[],
                        converged=Bool[],
                        iterations=Int[],
                        f_evals=Int[],
                        g_evals=Int[],
                        hvp_evals=Int[],
                        run_time=Float64[],
                        f_seq=Vector{Float64}[],
                        g_seq=Vector{Float64}[],
                        r_seq=Vector{Float64}[],
                        λ_seq=Vector{Float64}[],
                        krylov_iterations=Vector{Float64}[],
                        relative_error=Float64[],
                        status=String[])

        for i=1:nrow(data[solvers[1]])
            best = 0
            min_time = Inf
            min_error = Inf

            for (j,solver) in enumerate(solvers)
                row = data[solver][i,:]

                if row[:converged] && row[:run_time] < min_time
                    best = j
                    min_time = row[:run_time]
                elseif best == 0 && row[:relative_error] < min_error
                    best = j
                end
            end

            push!(df, data[solvers[best]][i,:])
            df[i,:status] = String(solvers[best])

        end

        # show(df)

        data[:rsfn_meta] = df

        save_stats(data, file, force=true)
        
    end
end