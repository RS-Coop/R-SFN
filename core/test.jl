using CUTEst, NLPModels, Plots

include("solvers/solvers.jl")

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

# prob = "SPIN2LS"
prob = "DIXON3DQ"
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

itmax = 50
time_limit = 60.0

println("Running ARC...")
arc_stats = arc!(copy(x0), f, fg!, H, itmax=itmax, time_limit=time_limit, atol=1e-5, rtol=1e-6)
println("Finished \n")

println("Running RSFN-GLK...")
rsfn_gl_stats = rsfn!(copy(x0), f, fg!, H, mode=:GLKSolver, itmax=0, time_limit=time_limit, linesearch=true, atol=1e-5, rtol=1e-6)
println("Finished \n")

# println("Running RSFN-GCK...")
# rsfn_gc_stats = rsfn!(copy(x0), f, fg!, H, mode=:GCKSolver, itmax=0, time_limit=time_limit, linesearch=true, atol=1e-5, rtol=1e-6)
# println("Finished \n")

println("Running RSFN-E...")
rsfn_e_stats = rsfn!(copy(x0), f, fg!, H, mode=:EigenSolver, itmax=0, time_limit=time_limit, linesearch=true, atol=1e-5, rtol=1e-6)
println("Finished \n")

println("Running RSFN-LFA...")
rsfn_lfa_stats = rsfn!(copy(x0), f, fg!, H, mode=:LFASolver, itmax=itmax, time_limit=time_limit, linesearch=true, adapt=true, max_rank=1000, depth=4, M=1e-8, atol=1e-5, rtol=1e-6)
println("Finished \n")

# println("Running RSFN-N...")
# rsfn_n_stats = rsfn!(copy(x0), f, fg!, H, mode=:NystromSolver, itmax=itmax, time_limit=time_limit, linesearch=true, atol=1e-5, rtol=1e-6)
# println("Finished \n")

# gd_stats = gd!(copy(x0), f, fg!, H, itmax=itmax, time_limit=time_limit, linesearch=true, atol=1e-5, rtol=1e-6)

#########

println("ARC...")
show(arc_stats)

print('\n')

println("RSFN-GL...")
show(rsfn_gl_stats)

print('\n')

# println("RSFN-GC...")
# show(rsfn_gc_stats)

# print('\n')

println("RSFN-E...")
show(rsfn_e_stats)

print('\n')

println("RSFN-LFA...")
show(rsfn_lfa_stats)

# print('\n')

# println("RSFN-N...")
# show(rsfn_n_stats)

# println("GD...")
# show(gd_stats)

#########

fplot = plot(xlabel="Iteration",
                ylabel="Function Value",
                yaxis=:log,
                legend=false)

m = minimum([arc_stats.f_seq[end], rsfn_gl_stats.f_seq[end], rsfn_e_stats.f_seq[end], rsfn_lfa_stats.f_seq[end]]) - 1e-8

plot!(fplot, collect(0:length(arc_stats.f_seq)-1), arc_stats.f_seq.-m, w=3, label="ARC")
plot!(fplot, collect(0:length(rsfn_gl_stats.f_seq)-1), rsfn_gl_stats.f_seq.-m, w=3, label="R-SFN-GL")
# plot!(fplot, collect(0:length(rsfn_gc_stats.f_seq)-1), rsfn_gc_stats.f_seq.-m, w=3, label="R-SFN-GC")
plot!(fplot, collect(0:length(rsfn_e_stats.f_seq)-1), rsfn_e_stats.f_seq.-m, w=3, label="R-SFN-E")
plot!(fplot, collect(0:length(rsfn_lfa_stats.f_seq)-1), rsfn_lfa_stats.f_seq.-m, w=3, label="R-SFN-LFA")
# plot!(fplot, collect(0:length(rsfn_n_stats.f_seq)-1), rsfn_n_stats.f_seq.-m, w=3, label="R-SFN-N")
# plot!(fplot, collect(0:length(gd_stats.f_seq)-1), gd_stats.f_seq.-m, w=3, label="GD")

#
gplot= plot(xlabel="Iteration",
                ylabel="Gradient Norm",
                yaxis=:log,
                legend=false)

plot!(gplot, collect(0:length(arc_stats.g_seq)-1), arc_stats.g_seq, w=3, label="ARC")
plot!(gplot, collect(0:length(rsfn_gl_stats.g_seq)-1), rsfn_gl_stats.g_seq, w=3, label="R-SFN-GL")
# plot!(gplot, collect(0:length(rsfn_gc_stats.g_seq)-1), rsfn_gc_stats.g_seq, w=3, label="R-SFN-GC")
plot!(gplot, collect(0:length(rsfn_e_stats.g_seq)-1), rsfn_e_stats.g_seq, w=3, label="R-SFN-E")
plot!(gplot, collect(0:length(rsfn_lfa_stats.g_seq)-1), rsfn_lfa_stats.g_seq, w=3, label="R-SFN-LFA")
# plot!(gplot, collect(0:length(rsfn_n_stats.g_seq)-1), rsfn_n_stats.g_seq, w=3, label="R-SFN-N")
# plot!(gplot, collect(0:length(gd_stats.g_seq)-1), gd_stats.g_seq, w=3, label="GD")

#
kplot = plot(xlabel="Iteration",
                ylabel="Krylov Iterations",
                legend=false)

plot!(kplot, collect(1:length(arc_stats.krylov_iterations)), arc_stats.krylov_iterations, w=3, label="ARC")
plot!(kplot, collect(1:length(rsfn_gl_stats.krylov_iterations)), rsfn_gl_stats.krylov_iterations, w=3, label="R-SFN-GL")
# plot!(kplot, collect(1:length(rsfn_gc_stats.krylov_iterations)), rsfn_gc_stats.krylov_iterations, w=3, label="R-SFN-GC")
plot!(kplot, collect(0:length(rsfn_e_stats.krylov_iterations)-1), rsfn_e_stats.krylov_iterations, w=3, label="R-SFN-E")
plot!(kplot, collect(0:length(rsfn_lfa_stats.krylov_iterations)-1), rsfn_lfa_stats.krylov_iterations, w=3, label="R-SFN-LFA")
# plot!(kplot, collect(0:length(rsfn_n_stats.krylov_iterations)-1), rsfn_n_stats.krylov_iterations, w=3, label="R-SFN-N")

#
lplot = plot(xlabel="",
                ylabel="",
                legend=true)

plot!(lplot, collect(1:10), zeros(10), w=3, label="ARC")
plot!(lplot, collect(1:10), zeros(10), w=3, label="R-SFN-GL")
# plot!(lplot, collect(1:10), zeros(10), w=3, label="R-SFN-GC")
plot!(lplot, collect(1:10), zeros(10), w=3, label="R-SFN-E")
plot!(lplot, collect(1:10), zeros(10), w=3, label="R-SFN-LFA")
# plot!(lplot, collect(1:10), zeros(10), w=3, label="R-SFN-N")
# plot!(lplot, collect(1:10), zeros(10), w=3, label="GD")

plot(fplot, gplot, kplot, lplot)
savefig("logs/figures/$(prob).pdf")