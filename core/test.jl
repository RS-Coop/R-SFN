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
# prob = "DMN15332LS"
prob = "ENSOLS"

###############################################################################

function make_model(prob)
    nlp = CUTEstModel(prob)
    x0 = nlp.meta.x0
    return nlp, x0
end

###############################################################################

solver1 = RSFN
solver2 = ARC

max_iter = 2000
max_time = 60.

nlp, x1 = make_model(prob)
stats_1 = minimize!(solver1, x1, nlp; eigenstep=true, M=nothing, M₊=1e1, M₋=0.25, adapt=true, max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
# stats_1 = minimize!(solver1, x1, nlp; solver=EigenSolver, eigenstep=true, M=nothing, max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)
display(stats_1)

nlp, x2 = make_model(prob)
stats_2 = minimize!(solver2, x2, nlp; max_iter=max_iter, max_time=max_time, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)
display(stats_2)

###############################################################################

# Gradient
gplot= plot(xlabel="Iteration",
                ylabel="Gradient Norm",
                yaxis=:log,
                legend=false)

plot!(gplot, collect(0:length(stats_1.gradient_norms)-1), stats_1.gradient_norms, w=3, label="Solver 1: "*string(solver1))
plot!(gplot, collect(0:length(stats_2.gradient_norms)-1), stats_2.gradient_norms, w=3, label="Solver 2: "*string(solver2))


# Krylov iterations
kplot = plot(xlabel="Iteration",
                ylabel="Krylov Iterations",
                yaxis=:log,
                legend=false)

plot!(kplot, collect(0:length(stats_1.krylov_iterations)-1), stats_1.krylov_iterations, w=3, label="Solver 1: "*string(solver1))
plot!(kplot, collect(0:length(stats_2.krylov_iterations)-1), stats_2.krylov_iterations, w=3, label="Solver 2: "*string(solver2))

# Residual
rplot = plot(xlabel="Iteration",
                ylabel="Residual Norm",
                yaxis=:log,
                legend=false)

plot!(rplot, collect(0:length(stats_1.residual_norms)-1), stats_1.residual_norms .+ 1e-12, w=3, label="Solver 1: "*string(solver1))
plot!(rplot, collect(0:length(stats_2.residual_norms)-1), stats_2.residual_norms .+ 1e-12, w=3, label="Solver 2: "*string(solver2))

# Regularization
mplot = plot(xlabel="Iteration",
                ylabel="Regularization",
                yaxis=:log,
                legend=:bottomright)

plot!(mplot, collect(0:length(stats_1.regularization_values)-1), stats_1.regularization_values, w=3, label="Solver 1: "*string(solver1))
plot!(mplot, collect(0:length(stats_2.regularization_values)-1), stats_2.regularization_values, w=3, label="Solver 2: "*string(solver2))

plot(gplot, kplot, rplot, mplot)
savefig("logs/figures/$(prob).pdf")
