using CUTEst, NLPModels
using RSFN: RSFNOptimizer, minimize!

using Statistics
using BenchmarkTools

# problems = CUTEst.select(contype="unc")
problems = ["ROSENBR"]

for i = 1:size(problems,1)
    nlp = CUTEstModel(problems[i])

    x0 = nlp.meta.x0
    f(x) = obj(nlp, x)
    g!(x, g) = grad!(nlp, x, g)
    H!(x) = hess_op!(nlp, x, similar(x))

    opt = RSFNOptimizer(size(x0, 1), typeof(x0))

    fval = minimize!(opt, x0, f, g!, H!)

    finalize(nlp)

    #save data
end
