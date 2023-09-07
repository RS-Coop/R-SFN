using CUTEst, NLPModels
using SFN: SFNOptimizer, minimize!
using Statistics
using BenchmarkTools
using JLD2: save

include("methods.jl")

###############################################################################

problems = CUTEst.select(contype="unc")
# problems = ["ROSENBR"]

labels = ["R-SFN", "SFN (AD)", "Newton (AD)", "Gradient Descent"]

fvals = zeros(length(problems), length(labels))

itmax = 100

###############################################################################

for i in eachindex(problems)
    println("Starting on $(problems[i])...")

    nlp = CUTEstModel(problems[i])

    x0 = nlp.meta.x0
    f(x) = obj(nlp, x)
    g!(x, g) = grad!(nlp, x, g)
    H(x) = hess_op(nlp, x)

    #SFN (M=0)
    opt = SFNOptimizer(size(x0, 1), typeof(x0), M=0)
    fvals[i, 1] = last(minimize!(opt, x0, f, g!, H, itmax=itmax))

    #R-SFN (M=1)
    opt = SFNOptimizer(size(x0, 1), typeof(x0))
    fvals[i, 2] = last(minimize!(opt, x0, f, g!, H, itmax=itmax))

    #Newton
    fvals[i, 3] = last(newton!(x0, f, g!, H, itmax=itmax))

    #Gradient Descent
    fvals[i, 4] = last(gradient_descent!(x0, f, g!, itmax=itmax))

    finalize(nlp)
end

save_data = Dict("labels"=>labels, "fvals"=>fvals)

save("logs/data/cutest.jld2", save_data)
