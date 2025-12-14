using CUTEst, NLPModels, Plots, Random

include("solvers.jl")

#########

"""
"Good" Problems
"""
prob = "CYCLOOCFLS"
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

# prob = "KOWOSB"

#########

nlp = CUTEstModel(prob)

x0 = nlp.meta.x0
f(x) = obj(nlp, x)
fg!(g, x) = objgrad!(nlp, x, g)[1]
H(x) = hess_op(nlp, x)

println("Dimension: ", length(x0))

#########

# max_iter = typemax(Int)
max_iter = 100
max_time = 30.

println("Running Block LFA 1...")
block_lfa_1 = rsfn!(copy(x0), f, fg!, H; solver=BlockLFASolver, max_iter=max_iter, max_time=max_time, η=1., M=1e-8, depth=2*Int(ceil(log2(length(x0)))), block_size=1, atol=1e-5, rtol=1e-6)
show(block_lfa_1)

println()

println("Running Block LFA 2...")
block_lfa_2 = rsfn!(copy(x0), f, fg!, H; solver=BlockLFASolver, max_iter=max_iter, max_time=max_time, η=1., M=1e-8, depth=Int(ceil(log2(length(x0)))), block_size=2, atol=1e-5, rtol=1e-6)
show(block_lfa_2)

# println()

# println("Running Block LFA 5...")
# block_lfa_5 = rsfn!(copy(x0), f, fg!, H; solver=BlockLFASolver, max_iter=max_iter, max_time=max_time, η=1., M=1e-8, depth=Int(ceil(log2(length(x0)))), block_size=5, atol=1e-5, rtol=1e-6)
# show(block_lfa_5)

#########

finalize(nlp)

#########
#
gplot= plot(xlabel="Iteration",
                ylabel="Gradient Norm",
                title="CUTEst "*prob,
                yaxis=:log)

colors = palette(:auto)

plot!(gplot, collect(0:length(block_lfa_1.g_seq)-1), block_lfa_1.g_seq, w=3, label="Block (1) LFA", c=colors[3])
plot!(gplot, collect(0:length(block_lfa_2.g_seq)-1), block_lfa_2.g_seq, w=3, label="Block (2) LFA", c=colors[2])
# plot!(gplot, collect(0:length(block_lfa_5.g_seq)-1), block_lfa_5.g_seq, w=3, label="Block (5) LFA")

plot!(gplot, legend=:bottomright)

plot(gplot)
savefig("logs/figures/$(prob).pdf")