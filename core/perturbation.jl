using CUTEst, NLPModels, Plots, Random

include("solvers.jl")

###############################################################################

function make_model(prob)
    nlp = CUTEstModel(prob)
    x0 = nlp.meta.x0
    f(x) = obj(nlp, x)
    fg!(g, x) = objgrad!(nlp, x, g)[1]
    H(x) = hess_op(nlp, x)
    return nlp, x0, f, fg!, H
end

###############################################################################

prob = "DMN15332LS"

Random.seed!(464065954)

max_iter = 200
max_time = 60.

plt = plot(title=prob,
            xlabel="Iteration",
            ylabel="Function Value",
            legend=:topright,
            yaxis=:log10)

for solver in [:rsfn_eigen, :rsfn_eigen_nopert, :rsfn, :rsfn_nopert]
    println(labels[solver])

    nlp, x, f, fg!, H = make_model(prob)
    stats = solvers[solver](x, f, fg!, H; max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
    finalize(nlp)

    show(stats)

    plot!(plt, collect(0:length(stats.g_seq) - 1), stats.g_seq, w=3, label=labels[solver])
end

savefig("logs/figures/Perturbation-$prob.pdf")
