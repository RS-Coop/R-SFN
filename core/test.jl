using CUTEst, NLPModels, Plots

include("solvers/solvers.jl")

#########

# prob = "BOX"
# prob = "SCHMVETT"
# prob = "DMN37142LS"
prob = "MISRA1CLS"

#########

nlp = CUTEstModel(prob)

x0 = nlp.meta.x0
f(x) = obj(nlp, x)
fg!(g, x) = objgrad!(nlp, x, g)[1]
H(x) = hess_op(nlp, x)

println("Dimension: ", length(x0))
println()

Hv = H(x0)
pert = 0.1*randn(length(x0))

println("M ≈ ", norm(Hv*pert)/norm(pert))

g1 = similar(x0)
g2 = similar(x0)
fg!(g1, x0)
fg!(g2, x0+pert)
println("M ≈ ", 2*norm(g2-g1-(Hv*pert))/norm(pert)^2)

println(norm(g2), norm(g1), norm(Hv*pert))
println(2*norm(g2-g1-(Hv*pert)), norm(pert)^2)

exit()

#########

x = copy(x0)
# x_rsfn = copy(x0)
# x_rsfn_k = copy(x0)
# x_gd = copy(x0)

arc_stats = arc!(copy(x), f, fg!, H, itmax=25, time_limit=60.0, atol=1e-5, rtol=1e-6)
rsfn_stats = rsfn!(copy(x), f, fg!, H, mode=:KrylovSolver, itmax=25, time_limit=60.0, linesearch=true, atol=1e-5, rtol=1e-6)
println(" ")
rsfn_k_stats = rsfn!(copy(x), f, fg!, H, mode=:KrylovKitSolver, itmax=25, time_limit=60.0, linesearch=true, atol=1e-5, rtol=1e-6)
println(" ")
rsfn_e_stats = rsfn!(copy(x), f, fg!, H, mode=:EigenSolver, itmax=25, time_limit=60.0, linesearch=true, atol=1e-5, rtol=1e-6)
# gd_stats = gd!(copy(x0), f, fg!, H, itmax=1000, time_limit=60.0, linesearch=true, atol=1e-5, rtol=1e-6)

#########

println("ARC Converged: ", arc_stats.converged, " Status: ", arc_stats.status, " Iterations: ", arc_stats.iterations)
println("R-SFN Converged: ", rsfn_stats.converged, " Status: ", rsfn_stats.status, " Iterations: ", rsfn_stats.iterations)
println("R-SFN-K Converged: ", rsfn_k_stats.converged, " Status: ", rsfn_k_stats.status)
println("R-SFN-E Converged: ", rsfn_e_stats.converged, " Status: ", rsfn_e_stats.status)
# println("GD Converged: ", gd_stats.converged)

println("Avg. ARC Krylov Iterations: ", mean(arc_stats.krylov_iterations))
println("Avg. R-SFN-K Krylov Iterations: ", mean(rsfn_stats.krylov_iterations))

# println("Solution difference: ", norm(x_arc-x_rsfn))

#########

plot(xlabel="Iteration",
        ylabel="Function Value",
        legend=:topright,
        yaxis=:log)

m = minimum([rsfn_e_stats.f_seq[end], rsfn_k_stats.f_seq[end], rsfn_stats.f_seq[end], arc_stats.f_seq[end]]) - 1e-12

plot!(collect(0:length(arc_stats.f_seq)-1), arc_stats.f_seq.-m, w=3, label="ARC")
plot!(collect(0:length(rsfn_stats.f_seq)-1), rsfn_stats.f_seq.-m, w=3, label="R-SFN")
plot!(collect(0:length(rsfn_k_stats.f_seq)-1), rsfn_k_stats.f_seq.-m, w=3, label="R-SFN-K")
plot!(collect(0:length(rsfn_e_stats.f_seq)-1), rsfn_e_stats.f_seq.-m, w=3, label="R-SFN-E")
# plot!(collect(0:length(gd_stats.f_seq)-1), gd_stats.f_seq, w=3, label="GD")

savefig("logs/figures/$(prob)_f.pdf")

# plot(xlabel="Iteration",
#         ylabel="Gradient Norm",
#         legend=:topright,
#         yaxis=:log)

# plot!(collect(0:length(arc_stats.g_seq)-1), arc_stats.g_seq, w=3, label="ARC")
# plot!(collect(0:length(rsfn_stats.g_seq)-1), rsfn_stats.g_seq, w=3, label="R-SFN-K")
# plot!(collect(0:length(rsfn_k_stats.g_seq)-1), rsfn_k_stats.g_seq, w=3, label="R-SFN-E")
# # plot!(collect(0:length(gd_stats.g_seq)-1), gd_stats.g_seq, w=3, label="GD")

# savefig("logs/figures/$(prob)_g.pdf")