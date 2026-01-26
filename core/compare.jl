using DataFrames
using SolverBenchmark: load_stats

function parse_(s)
    t = Float64[]
    for p in split(s, ",")
        push!(t, lowercase(strip(p)))
        push!(t, p == "missing" ? 0. : parse(Float64, p))
    end
    return t
end

function rsfn_compare(solver1=:rsfn_M_adaptive, solver2=:rsfn_meta)

    data = load_stats("logs/data/cutest_full")

    df = DataFrame(problem = data[solver1].label,
                    dim = data[solver1].dim,
                    solver1 = data[solver1].converged,
                    solver2 = data[solver2].converged,
                    Δ_time = (data[solver1].runtime .- data[solver2].runtime) ./ data[solver2].runtime,
                    Δ_iterations = data[solver1].iterations .- data[solver2].iterations,
                    Δ_evaluations = (data[solver1].f_evals .+ data[solver1].g_evals .+ data[solver1].hvp_evals) 
                                    .- (data[solver2].f_evals .+ data[solver2].g_evals .+ data[solver2].hvp_evals),
                    Δ_krylov_max = [(data[solver1].k_seq .- data[solver2].k_seq)[i][1] for i=1:287],
                    Δ_krylov_avg = [(data[solver1].k_seq .- data[solver2].k_seq)[i][2] for i=1:287]
        )

    #return df
    return df[df[:,:Δ_time] .>= 1.0 .&& df[:,:solver2] .== true, :]
end