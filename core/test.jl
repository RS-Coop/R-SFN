using CUTEst, NLPModels, Plots

include("solvers.jl")

#########

# prob = "DMN37142LS"
# prob = "DMN37143LS"
# prob = "DMN15332LS"
# prob = "DMN15102LS"
# prob = "DIAMON2DLS"
# prob = "BOX"
# prob = "SCHMVETT"
# prob = "HAHN1LS"
# prob = "OSCIPATH"
# prob = "FBRAIN3LS"
# prob = "GAUSS2LS"
# prob = "ARGLINB"
# prob = "PENALTY3"
# prob = "TRIGON1"
# prob = "KIRBY2LS"
# prob = "VIBRBEAM"
# prob = "BENNETT5LS"
# prob = "YATP1LS"
# prob = "HYDC20LS"
# prob = "NELSONLS"

# prob = "SPARSINE"
# prob = "SPIN2LS"
# prob = "DIXON3DQ"
# prob = "CURLY20"
# prob = "EIGENCLS"
# prob = "EIGENALS"
# prob = "INDEFM" #convergence issue
# prob = "INDEF"
# prob = "CURLY10" #convergence issue
# prob = "GENHUMPS"
# prob = "NONMSQRT"

# prob = "SPMSRTLS" #Why does this work with 80, but not larger
# prob = "SSCOSINE" #Eventually it needs way more accuracy, i.e Krylov iterations
# prob = "CURLY30"
# prob = "SCURLY10" 
# prob = "SCURLY20"
# prob = "SCURLY30"
# prob = "EG2"

# prob = "GENROSE"
# prob = "NCB20B"
# prob = "SPMSRTLS"
# prob = "LIARWHD"

# prob = "DMN15333LS"

prob = "BDQRTIC"

#########

nlp = CUTEstModel(prob)

x0 = nlp.meta.x0
f(x) = obj(nlp, x)
fg!(g, x) = objgrad!(nlp, x, g)[1]
H(x) = hess_op(nlp, x)

println("Dimension: ", length(x0))
# println()

# Hv = H(x0)
# pert = 0.1*randn(length(x0))

# println("M ≈ ", norm(Hv*pert)/norm(pert))

# g1 = similar(x0)
# g2 = similar(x0)
# fg!(g1, x0)
# fg!(g2, x0+pert)
# println("M ≈ ", 2*norm(g2-g1-(Hv*pert))/norm(pert)^2)

# println(norm(g2), norm(g1), norm(Hv*pert))
# println(2*norm(g2-g1-(Hv*pert)), norm(pert)^2)
# println(g2)

# exit()

#########

x = copy(x0)
# x_rsfn = copy(x0)
# x_rsfn_k = copy(x0)
# x_gd = copy(x0)

# max_iter = typemax(Int)
max_iter = 100
max_time = 100.

println("Running ARC...")
arc_stats = arc!(copy(x0), f, fg!, H, max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
show(arc_stats)

println()

println("Running RSFN...")
rsfn_stats = rsfn!(copy(x0), f, fg!, H; max_iter=max_iter, max_time=max_time, η=1., adapt=true, M=NaN, α=0.25, levels=1, atol=1e-5, rtol=1e-6, history=true)
# rsfn_stats = newton!(copy(x0), f, fg!, H; max_iter=max_iter, max_time=max_time,posdef=false,atol=1e-5, rtol=1e-6)
show(rsfn_stats)

# gd_stats = gd!(copy(x0), f, fg!, H, max_iter=max_iter, max_time=max_time, linesearch=true, atol=1e-5, rtol=1e-6)

#########

finalize(nlp)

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