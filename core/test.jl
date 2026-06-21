using CUTEst, NLPModels, Plots

include("solvers.jl")

#########

prob = "EIGENALS"
prob = "CYCLOOCFLS"
# prob = "VESUVIALS"
# prob = "CHAINWOO"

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

solver1 = :rsfn
solver2 = :rsfn

max_iter = 100
max_time = 30.

println("Running $(string(solver1))...")

nlp, x1, f, fg!, H = make_model(prob)
# stats_1 = minimize!(copy(x0), f, fg!, H, Val(solver1); max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
stats_1 = minimize!(x1, f, fg!, H, Val(solver1); solver=BlockLFASolver, enrichment_flag=false, M=NaN, α=0.25, block_size=1, depth=2*ceil(Int, log2(length(x1))), max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
# stats_1 = minimize!(copy(x0), f, fg!, H, Val(solver1); max_iter=max_iter, max_time=max_time, η=1., M=1e5, adapt=false, α=0.1, min_depth=1, levels=1, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)
show(stats_1)

println()

println("Running $(string(solver2))...")

nlp, x2, f, fg!, H = make_model(prob)
# stats_2 = minimize!(copy(x0), f, fg!, H, Val(solver2); solver=BlockARCSolver, linesearch=search_bARC!, enrichment_flag=true, depth=2, max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
stats_2 = minimize!(x2, f, fg!, H, Val(solver2); solver=BlockLFASolver, enrichment_flag=true, M=NaN, α=0.25, block_size=2, depth=ceil(Int, log2(length(x1))), max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
# stats_2 = minimize!(copy(x0), f, fg!, H, Val(solver2); max_iter=max_iter, max_time=max_time, η=1., M=NaN, adapt=true, α=0.25, min_depth=1, levels=1, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)
show(stats_2)

#########

#
gplot= plot(xlabel="Iteration",
                ylabel="Gradient Norm",
                yaxis=:log,
                legend=:bottomright)

plot!(gplot, collect(0:length(stats_1.g_seq)-1), stats_1.g_seq, w=3, label="R-SFN (b=1)")
plot!(gplot, collect(0:length(stats_2.g_seq)-1), stats_2.g_seq, w=3, label="R-SFN (b=2)")

# #
# kplot = plot(xlabel="Iteration",
#                 ylabel="Krylov Iterations",
#                 yaxis=:log,
#                 legend=false)

# plot!(kplot, collect(0:length(stats_1.k_seq)-1), stats_1.k_seq, w=3, label=string(solver1))
# plot!(kplot, collect(0:length(stats_2.k_seq)-1), stats_2.k_seq, w=3, label=string(solver2))

# #
# rplot = plot(xlabel="Iteration",
#                 ylabel="Residual Norm",
#                 yaxis=:log,
#                 legend=false)

# plot!(rplot, collect(0:length(stats_1.r_seq)-1), stats_1.r_seq .+ 1e-8, w=3, label=string(solver1))
# plot!(rplot, collect(0:length(stats_2.r_seq)-1), stats_2.r_seq .+ 1e-8, w=3, label=string(solver2))

# #
# lplot = plot(xlabel="Iteration",
#                 ylabel="Regularization",
#                 yaxis=:log,
#                 legend=true)

# plot!(lplot, collect(0:length(stats_1.λ_seq)-1), stats_1.λ_seq .+ 1e-8, w=3, label=string(solver1))
# plot!(lplot, collect(0:length(stats_2.λ_seq)-1), stats_2.λ_seq .+ 1e-8, w=3, label=string(solver2))

plot(gplot)
savefig("logs/figures/$(prob).pdf")