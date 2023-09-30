using SFN: minimize!
using JLD2: save

include("methods.jl")

###############################################################################

function rosenbrock(x::T) where T<:AbstractVector
    res = 0.0
    for i = 1:size(x,1)-1
        res += 100*(x[i+1]-x[i]^2)^2 + (1-x[i])^2
    end
    return res
end

###############################################################################

labels = ["R-SFN (M=0)", "R-SFN (M=1)", "R-SFN (M=10)", "Newton (α=1)"]

save_data = Dict("labels"=>labels,
                    labels[1]=>Vector,
                    labels[2]=>Vector,
                    labels[3]=>Vector,
                    labels[4]=>Vector)

dim = 10
maxIter = 1000
quad_order = 197

opt = SFNOptimizer(dim, M=0, quad_order=quad_order)
save_data[labels[1]] = minimize!(opt, zeros(dim), rosenbrock, itmax=maxIter)

opt = SFNOptimizer(dim, M=1, quad_order=quad_order)
save_data[labels[2]] = minimize!(opt, zeros(dim), rosenbrock, itmax=maxIter)

opt = SFNOptimizer(dim, M=10, quad_order=quad_order)
save_data[labels[3]] = minimize!(opt, zeros(dim), rosenbrock, itmax=maxIter)

save_data[labels[4]] = newton!(zeros(dim), rosenbrock, itmax=maxIter)

save("logs/data/rosenbrock_d10.jld2", save_data)

###############################################################################

labels = ["R-SFN (M=0)", "R-SFN (M=1)", "R-SFN (M=10)", "Newton (α=0.5)"]

save_data = Dict("labels"=>labels,
                    labels[1]=>Vector,
                    labels[2]=>Vector,
                    labels[3]=>Vector,
                    labels[4]=>Vector)

dim = 100
maxIter = 1000
quad_order = 197

opt = SFNOptimizer(dim, M=0, quad_order=quad_order)
save_data[labels[1]] = minimize!(opt, zeros(dim), rosenbrock, itmax=maxIter)

opt = SFNOptimizer(dim, M=1, quad_order=quad_order)
save_data[labels[2]] = minimize!(opt, zeros(dim), rosenbrock, itmax=maxIter)

opt = SFNOptimizer(dim, M=10, quad_order=quad_order)
save_data[labels[3]] = minimize!(opt, zeros(dim), rosenbrock, itmax=maxIter)

save_data[labels[4]] = newton!(zeros(dim), rosenbrock, α=0.5, itmax=maxIter)

save("logs/data/rosenbrock_d100.jld2", save_data)