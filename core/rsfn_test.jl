using CUTEst, NLPModels, Plots

include("solvers.jl")

#########

# prob = "VAREIGVL"
# prob = "LIARWHD"
# prob = "CERI651BLS"

# prob = "GENHUMPS"

prob = "FLETBV3M"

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

println("Running RSFN-Other...")

nlp, x0, f, fg!, H = make_model(prob)
rsfn_1_stats = rsfn!(copy(x0), f, fg!, H; max_iter=max_iter, max_time=max_time, η=1., M=NaN, adapt=true, α=0.25, min_depth=1, levels=1, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)

show(rsfn_1_stats)

println()

println("Running RSFN-M-Adaptive...")

nlp, x0, f, fg!, H = make_model(prob)
rsfn_2_stats = rsfn!(copy(x0), f, fg!, H; max_iter=max_iter, max_time=max_time, η=1., M=NaN, adapt=true, α=0.25, min_depth=2, levels=1, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)

show(rsfn_2_stats)

#########

fplot = plot(xlabel="Iteration",
                ylabel="Function Value",
                yaxis=:log,
                legend=false)

m = minimum([rsfn_1_stats.f_seq[end], rsfn_2_stats.f_seq[end]]) - 1e-8

plot!(fplot, collect(0:length(rsfn_1_stats.f_seq)-1), rsfn_1_stats.f_seq.-m, w=3, label="RSFN-Other")
plot!(fplot, collect(0:length(rsfn_2_stats.f_seq)-1), rsfn_2_stats.f_seq.-m, w=3, label="RSFN-M-Adaptive")

#
gplot= plot(xlabel="Iteration",
                ylabel="Gradient Norm",
                yaxis=:log,
                legend=false)

plot!(gplot, collect(0:length(rsfn_1_stats.g_seq)-1), rsfn_1_stats.g_seq, w=3, label="RSFN-Other")
plot!(gplot, collect(0:length(rsfn_2_stats.g_seq)-1), rsfn_2_stats.g_seq, w=3, label="RSFN-M-Adaptive")

#
kplot = plot(xlabel="Iteration",
                ylabel="Krylov Iterations",
                legend=false)

plot!(kplot, collect(0:length(rsfn_1_stats.k_seq)-1), rsfn_1_stats.k_seq, w=3, label="RSFN-Other")
plot!(kplot, collect(0:length(rsfn_2_stats.k_seq)-1), rsfn_2_stats.k_seq, w=3, label="RSFN-M-Adaptive")

#
rplot = plot(xlabel="Iteration",
                ylabel="Residual Norm",
                yaxis=:log,
                legend=false)

plot!(rplot, collect(0:length(rsfn_1_stats.r_seq)-1), rsfn_1_stats.r_seq .+ 1e-8, w=3, label="RSFN-Other")
plot!(rplot, collect(0:length(rsfn_2_stats.r_seq)-1), rsfn_2_stats.r_seq .+ 1e-8, w=3, label="RSFN-M-Adaptive")

#
lplot = plot(xlabel="Iteration",
                ylabel="Regularization",
                yaxis=:log,
                legend=true)

plot!(lplot, collect(0:length(rsfn_1_stats.λ_seq)-1), rsfn_1_stats.λ_seq .+ 1e-8, w=3, label="RSFN-Other")
plot!(lplot, collect(0:length(rsfn_2_stats.λ_seq)-1), rsfn_2_stats.λ_seq .+ 1e-8, w=3, label="RSFN-M-Adaptive")

plot(fplot, gplot, kplot, rplot, lplot)
savefig("logs/figures/$(prob).pdf")