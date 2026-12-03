using DataFrames
using SolverBenchmark: load_stats

function ind_conv(converged)
    return converged ? 1.0 : Inf
end

function rsfn_compare(solver1=:rsfn, solver2=:rsfn_meta)

    data = load_stats("logs/data/cutest_small")
    n = 164

    df = DataFrame(problem = data[solver1].label,
                    dim = data[solver1].dim,
                    solver1 = data[solver1].converged,
                    solver2 = data[solver2].converged,
                    Δ_time = (ind_conv.(data[solver1].converged).*data[solver1].runtime .- ind_conv.(data[solver2].converged).*data[solver2].runtime) ./ data[solver2].runtime,
                    Δ_iterations = data[solver1].iterations .- data[solver2].iterations,
                    Δ_evaluations = (data[solver1].function_evals .+ data[solver1].gradient_evals .+ data[solver1].hessian_evals)
                                    .- (data[solver2].function_evals .+ data[solver2].gradient_evals .+ data[solver2].hessian_evals),
                    Δ_krylov_max = [(data[solver1].krylov_iterations .- data[solver2].krylov_iterations)[i][1] for i=1:n],
                    Δ_krylov_avg = [(data[solver1].krylov_iterations .- data[solver2].krylov_iterations)[i][2] for i=1:n],
                    Δ_f = [abs((data[solver1].function_values .- data[solver2].function_values)[i][2]) for i=1:n],
                    stats = data[solver2].status
        )

    # return df
    return df[(df[:,:solver1] .== false  .|| df[:,:Δ_time] .> 1.0) .&& df[:,:solver2] .== true, :]
    # return df[(df[:,:solver1] .== false  .|| df[:,:Δ_iterations] .> 10) .&& df[:,:solver2] .== true, :]
end
