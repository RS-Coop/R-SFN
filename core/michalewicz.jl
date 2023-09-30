using SFN: minimize!
using JLD2: save

include("methods.jl")

###############################################################################

function michalewicz(x::T) where T<:AbstractVector
    res = 0.0
    m = 10
    for i in eachindex(x)
        res += sin(x[i])*(sin((i*x[i]*2)/pi))^(2*m)
    end
    return -res
end

###############################################################################

labels = ["R-SFN (M=0)", "R-SFN (M=1)", "R-SFN (M=10)", "Newton (α=1)"]

save_data = Dict("labels"=>labels,
                    labels[1]=>Vector,
                    labels[2]=>Vector,
                    labels[3]=>Vector,
                    labels[4]=>Vector)

dim = 10
maxIter = 100
quad_order = 197

x0 = rand(Float64, dim)*pi

opt = SFNOptimizer(dim, M=0, quad_order=quad_order)
save_data[labels[1]] = minimize!(opt, copy(x0), michalewicz, itmax=maxIter)

opt = SFNOptimizer(dim, M=1, quad_order=quad_order)
save_data[labels[2]] = minimize!(opt, copy(x0), michalewicz, itmax=maxIter)

opt = SFNOptimizer(dim, M=10, quad_order=quad_order)
save_data[labels[3]] = minimize!(opt, copy(x0), michalewicz, itmax=maxIter)

save_data[labels[4]] = newton!(copy(x0), michalewicz, itmax=maxIter)

save("logs/data/michalewicz_d10.jld2", save_data)

###############################################################################

labels = ["R-SFN (M=0)", "R-SFN (M=1)", "R-SFN (M=10)", "Newton (α=0.5)"]

save_data = Dict("labels"=>labels,
                    labels[1]=>Vector,
                    labels[2]=>Vector,
                    labels[3]=>Vector,
                    labels[4]=>Vector)

dim = 100
maxIter = 100
quad_order = 197

x0 = rand(Float64, dim)*pi

opt = SFNOptimizer(dim, M=0, quad_order=quad_order)
save_data[labels[1]] = minimize!(opt, copy(x0), michalewicz, itmax=maxIter)

opt = SFNOptimizer(dim, M=1, quad_order=quad_order)
save_data[labels[2]] = minimize!(opt, copy(x0), michalewicz, itmax=maxIter)

opt = SFNOptimizer(dim, M=10, quad_order=quad_order)
save_data[labels[3]] = minimize!(opt, copy(x0), michalewicz, itmax=maxIter)

save_data[labels[4]] = newton!(copy(x0), michalewicz, α=0.5, itmax=maxIter)

save("logs/data/michalewicz_d100.jld2", save_data)