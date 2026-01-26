using CUTEst, NLPModels, Plots

include("solvers.jl")

#########

# prob = "VAREIGVL"
# prob = "LIARWHD"
# prob = "CERI651BLS"

# prob = "GENHUMPS"

prob = "VESUVIALS"

#########

function make_model(prob)
    nlp = CUTEstModel(prob)
    x0 = nlp.meta.x0
    f(x) = obj(nlp, x)
    fg!(g, x) = objgrad!(nlp, x, g)[1]
    H(x) = hess_op(nlp, x)
    return nlp, x0, f, fg!, H
end

#########

max_iter = 200
max_time = 30.

println("Running ARC...")

nlp, x0, f, fg!, H = make_model(prob)
arc_stats = arc!(copy(x0), f, fg!, H, max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)

show(arc_stats)

println()

println("Running RSFN...")

nlp, x0, f, fg!, H = make_model(prob)
rsfn_stats = rsfn!(copy(x0), f, fg!, H; max_iter=max_iter, max_time=max_time, η=1., M=NaN, adapt=true, α=0.25, levels=1, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)

show(rsfn_stats)

#########

fplot = plot(xlabel="Iteration",
                ylabel="Function Value",
                yaxis=:log,
                legend=false)

m = minimum([arc_stats.f_seq[end], rsfn_stats.f_seq[end]]) - 1e-8

plot!(fplot, collect(0:length(arc_stats.f_seq)-1), arc_stats.f_seq.-m, w=3, label="ARC")
plot!(fplot, collect(0:length(rsfn_stats.f_seq)-1), rsfn_stats.f_seq.-m, w=3, label="R-SFN")

#
gplot= plot(xlabel="Iteration",
                ylabel="Gradient Norm",
                yaxis=:log,
                legend=false)

plot!(gplot, collect(0:length(arc_stats.g_seq)-1), arc_stats.g_seq, w=3, label="ARC")
plot!(gplot, collect(0:length(rsfn_stats.g_seq)-1), rsfn_stats.g_seq, w=3, label="R-SFN")

#
kplot = plot(xlabel="Iteration",
                ylabel="Krylov Iterations",
                legend=false)

plot!(kplot, collect(0:length(arc_stats.k_seq)-1), arc_stats.k_seq, w=3, label="ARC")
plot!(kplot, collect(0:length(rsfn_stats.k_seq)-1), rsfn_stats.k_seq, w=3, label="R-SFN")

#
rplot = plot(xlabel="Iteration",
                ylabel="Residual Norm",
                yaxis=:log,
                legend=false)

plot!(rplot, collect(0:length(arc_stats.r_seq)-1), arc_stats.r_seq, w=3, label="ARC")
plot!(rplot, collect(0:length(rsfn_stats.r_seq)-1), rsfn_stats.r_seq, w=3, label="R-SFN")

#
lplot = plot(xlabel="Iteration",
                ylabel="Regularization",
                yaxis=:log,
                legend=true)

plot!(lplot, collect(0:length(arc_stats.λ_seq)-1), arc_stats.λ_seq, w=3, label="ARC")
plot!(lplot, collect(0:length(rsfn_stats.λ_seq)-1), rsfn_stats.λ_seq, w=3, label="R-SFN")

plot(fplot, gplot, kplot, rplot, lplot)
savefig("logs/figures/$(prob).pdf")