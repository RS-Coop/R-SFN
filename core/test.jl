using CUTEst, NLPModels, Plots

include("solvers.jl")

###############################################################################

# prob = "EIGENALS"
# prob = "CYCLOOCFLS"
# prob = "VESUVIALS"
# prob = "CHAINWOO"
# prob = "JUDGE"
# prob = "YATP1LS"
# prob = "SINQUAD"
# prob = "STREG"
# prob = "DMN37142LS"
# prob = "CHWIRUT2LS"
prob = "DJTL"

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

solver1 = :rsfn
solver2 = :rsfn

max_iter = 2000
max_time = 60.

println("Running $(string(solver1))...")

nlp, x, f, fg!, H = make_model(prob)
stats_1 = minimize!(x, f, fg!, H, Val(solver1); eigenstep=true, M=NaN, M₊=1e1, M₋=0.25, adapt=true, max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
# stats_1 = minimize!(x, f, fg!, H, Val(solver1); solver=EigenSolver, eigenstep=true, M=NaN, max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)
show(stats_1)

println()

println("Running $(string(solver2))...")

nlp, x2, f, fg!, H = make_model(prob)
# stats_2 = minimize!(x2, f, fg!, H, Val(solver2); max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
stats_2 = minimize!(x2, f, fg!, H, Val(solver2); solver=EigenSolver, eigenstep=true, M=NaN, M₊=1e1, M₋=0.25, max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
# stats_2 = minimize!(x2, f, fg!, H, Val(solver2); eigenstep=true, M=1e0, M₊=1e1, M₋=0.25, max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)
show(stats_2)

###############################################################################

# Gradient
gplot= plot(xlabel="Iteration",
                ylabel="Gradient Norm",
                yaxis=:log,
                legend=false)

plot!(gplot, collect(0:length(stats_1.g_seq)-1), stats_1.g_seq, w=3, label="Solver 1: "*string(solver1))
plot!(gplot, collect(0:length(stats_2.g_seq)-1), stats_2.g_seq, w=3, label="Solver 2: "*string(solver2))


# Krylov iterations
kplot = plot(xlabel="Iteration",
                ylabel="Krylov Iterations",
                yaxis=:log,
                legend=false)

plot!(kplot, collect(0:length(stats_1.k_seq)-1), stats_1.k_seq, w=3, label="Solver 1: "*string(solver1))
plot!(kplot, collect(0:length(stats_2.k_seq)-1), stats_2.k_seq, w=3, label="Solver 2: "*string(solver2))

# Residual
rplot = plot(xlabel="Iteration",
                ylabel="Residual Norm",
                yaxis=:log,
                legend=false)

plot!(rplot, collect(0:length(stats_1.r_seq)-1), stats_1.r_seq .+ 1e-12, w=3, label="Solver 1: "*string(solver1))
plot!(rplot, collect(0:length(stats_2.r_seq)-1), stats_2.r_seq .+ 1e-12, w=3, label="Solver 2: "*string(solver2))

# Regularization
mplot = plot(xlabel="Iteration",
                ylabel="Regularization",
                yaxis=:log,
                legend=:bottomright)

plot!(mplot, collect(0:length(stats_1.M_seq)-1), stats_1.M_seq, w=3, label="Solver 1: "*string(solver1))
plot!(mplot, collect(0:length(stats_2.M_seq)-1), stats_2.M_seq, w=3, label="Solver 2: "*string(solver2))

plot(gplot, kplot, rplot, mplot)
savefig("logs/figures/$(prob).pdf")
