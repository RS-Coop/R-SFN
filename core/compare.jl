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
                    Δ_evaluations = (data[solver1].f_evals .+ data[solver1].g_evals .+ data[solver1].hvp_evals)
                                    .- (data[solver2].f_evals .+ data[solver2].g_evals .+ data[solver2].hvp_evals),
                    Δ_krylov_max = [(data[solver1].k_seq .- data[solver2].k_seq)[i][1] for i=1:n],
                    Δ_krylov_avg = [(data[solver1].k_seq .- data[solver2].k_seq)[i][2] for i=1:n],
                    Δ_f = [abs((data[solver1].f_seq .- data[solver2].f_seq)[i][2]) for i=1:n],
                    stats = data[solver2].status
        )

    # return df
    return df[(df[:,:solver1] .== false  .|| df[:,:Δ_time] .> 1.0) .&& df[:,:solver2] .== true, :]
    # return df[(df[:,:solver1] .== false  .|| df[:,:Δ_iterations] .> 10) .&& df[:,:solver2] .== true, :]
end
