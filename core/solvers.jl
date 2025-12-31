using BenchmarkTools
using Statistics
using LinearAlgebra
using DataFrames
using QuasiNewton: newton!, arc!, rsfn!, QuasiNewtonStats, update!, elapsed, backtrack!, LFASolver, BlockLFASolver, EigenSolver

maximum_or_missing(itr) = isempty(itr) ? missing : maximum(itr)
mean_or_missing(itr) = isempty(itr) ? missing : mean(itr)

function update_stats!(stats::DataFrame, s::QuasiNewtonStats, extras::Tuple{Symbol, Union{String, Int64, Float64}}...)
    d = Dict(key=>getfield(s, key) for key in fieldnames(typeof(s)) if key != :history)
    
    for extra in extras
        d[extra[1]] = extra[2]
    end

    push!(stats, d)
end

#=
Solvers
=#
labels = Dict(:newton => "Newton (Line-search)",

                :arc => "ARC",

                :sfn_fixed => "SFN (Fixed Depth)",
                :sfn_adaptive => "SFN (Adaptive Depth)",

                :rsfn_fixed => "R-SFN (Fixed Depth)",
                :rsfn_adaptive => "R-SFN (Adaptive Depth)",
                :rsfn_M_fixed => "R-SFN M (Fixed Depth)",
                :rsfn_M_adaptive => "R-SFN M (Adaptive Depth)",

                :rsfn_fixed_backtrack => "R-SFN (Fixed Depth, Backtracking LS)",
                :rsfn_adaptive_backtrack => "R-SFN (Adaptive Depth, Backtracking LS)",
                :rsfn_M_fixed_backtrack => "R-SFN M (Fixed Depth, Backtracking LS)",
                :rsfn_M_adaptive_backtrack => "R-SFN M (Adaptive Depth, Backtracking LS)",

                :rsfn_block1_lfa => "Block (1) LFA",
                :rsfn_block2_lfa => "Block (2) LFA",
                :rsfn_block5_lfa => "Block (5) LFA",
                
                :rsfn_meta => "R-SFN (Meta)",)

solvers = Dict(#:newton => (args...; kwargs...) -> newton!(args...; posdef=false, kwargs...),
                :arc => (args...; kwargs...) -> arc!(args...; kwargs...),

                :sfn_fixed => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=false, levels=1, kwargs...),
                :sfn_adaptive => (args...; kwargs...) -> rsfn!(args...; M=0., adapt=true, levels=1, kwargs...),

                :rsfn_fixed => (args...; kwargs...) -> rsfn!(args...; M=1e-8, adapt=false, levels=1, kwargs...),
                :rsfn_adaptive => (args...; kwargs...) -> rsfn!(args...; M=1e-8,  adapt=true, levels=1, kwargs...),
                :rsfn_M_fixed => (args...; kwargs...) -> rsfn!(args...; M=NaN, adapt=false, levels=1, kwargs...),
                :rsfn_M_adaptive => (args...; kwargs...) -> rsfn!(args...; M=NaN, adapt=true, levels=1, kwargs...),

                :rsfn_fixed_backtrack => (args...; kwargs...) -> rsfn!(args...; M=1e-8, adapt=false, levels=1, linesearch=backtrack!, kwargs...),
                :rsfn_adaptive_backtrack => (args...; kwargs...) -> rsfn!(args...; M=1e-8,  adapt=true, levels=1, linesearch=backtrack!, kwargs...),
                :rsfn_M_fixed_backtrack => (args...; kwargs...) -> rsfn!(args...; M=NaN, adapt=false, levels=1, linesearch=backtrack!, kwargs...),
                :rsfn_M_adaptive_backtrack => (args...; kwargs...) -> rsfn!(args...; M=NaN, adapt=true, levels=1, linesearch=backtrack!, kwargs...),
                
                :rsfn_block1_lfa => (args...; kwargs...) -> rsfn!(args...; solver=BlockLFASolver, M=1e-8, block_size=1, kwargs...),
                :rsfn_block2_lfa => (args...; kwargs...) -> rsfn!(args...; solver=BlockLFASolver, M=1e-8, block_size=2, kwargs...),
                :rsfn_block5_lfa => (args...; kwargs...) -> rsfn!(args...; solver=BlockLFASolver, M=1e-8, block_size=5, kwargs...))

rosenbrock_solvers = [:newton, :arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive, :rsfn_M_fixed, :rsfn_M_adaptive]
michalewicz_solvers = [:newton, :arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive, :rsfn_M_fixed, :rsfn_M_adaptive]

# cutest_solvers = [:arc, :sfn_fixed, :sfn_adaptive, :rsfn_fixed, :rsfn_adaptive, :rsfn_M_fixed, :rsfn_M_adaptive]
# cutest_solvers = [keys(solvers)...]
# cutest_solvers = [:rsfn_block1_lfa, :rsfn_block2_lfa, :rsfn_block5_lfa]

cutest_solvers = [:arc,

                    :sfn_fixed,
                    :sfn_adaptive,

                    :rsfn_fixed,
                    :rsfn_adaptive,
                    :rsfn_M_fixed,
                    :rsfn_M_adaptive]

# cutest_solvers = [:arc,

#                     :sfn_fixed,
#                     :sfn_adaptive,

#                     :rsfn_fixed,
#                     :rsfn_adaptive,
#                     :rsfn_M_fixed,
#                     :rsfn_M_adaptive,

#                     :rsfn_fixed_backtrack,
#                     :rsfn_adaptive_backtrack,
#                     :rsfn_M_fixed_backtrack,
#                     :rsfn_M_adaptive_backtrack]