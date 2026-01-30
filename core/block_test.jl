using CUTEst, NLPModels, Plots, Random

using QuasiNewton: BlockLFASolver

include("solvers.jl")

#########

"""
"Good" Problems
"""
# prob = "CYCLOOCFLS"
# prob = "STRATEC"
# prob = "LRCOVTYPE"
# prob = "DIAMON2DLS"
# prob = "PARKCH"
# prob = "NCB20"

"""
Other problems
"""
# prob = "GENHUMPS"
# prob = "DIXMAANN"
# prob = "FBRAIN3LS"

prob = "CURLY10"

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

# max_iter = typemax(Int)
max_iter = 100
max_time = 60.

println("Running Block LFA 1...")

nlp, x0, f, fg!, H = make_model(prob)
block_lfa_1 = rsfn!(copy(x0), f, fg!, H; solver=BlockLFASolver, max_iter=0, max_time=max_time, η=1., M=1e-8, depth=500, block_size=1, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)

show(block_lfa_1)

println()

println("Running Block LFA 2...")

nlp, x0, f, fg!, H = make_model(prob)
block_lfa_2 = rsfn!(copy(x0), f, fg!, H; solver=BlockLFASolver, max_iter=max_iter, max_time=max_time, η=1., M=NaN, depth=500, block_size=2, atol=1e-5, rtol=1e-6, history=true)
finalize(nlp)

show(block_lfa_2)

#########
gplot= plot(xlabel="Iteration",
                ylabel="Gradient Norm",
                title="CUTEst "*prob,
                yaxis=:log)

colors = palette(:auto)

plot!(gplot, collect(0:length(block_lfa_1.g_seq)-1), block_lfa_1.g_seq, w=3, label="Block (1) LFA")
plot!(gplot, collect(0:length(block_lfa_2.g_seq)-1), block_lfa_2.g_seq, w=3, label="Block (2) LFA")

plot!(gplot, legend=:bottomright)

plot(gplot)
savefig("logs/figures/$(prob).pdf")