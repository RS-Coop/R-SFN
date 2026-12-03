using DifferentiationInterface
using Enzyme
using StatsBase
using Plots
using Random

using QuasiNewton: arc!, rsfn!, EigenSolver

Random.seed!(84120482)

###############################################################################

γ = 1e0

function quadratic(x::S) where S<:AbstractVector
    return x[1]^2 - γ*x[2]^2
end

# x0 = [1e-4, 1e-8] #
# x0 = [1e-4, 1e-8] #
x0 = [1e0, 1e-8]

solver(args...; kwargs...) = rsfn!(args...;
                                    M=1.0,
                                    solver=EigenSolver,
                                    linesearch=nothing,
                                    atol=1e-5,
                                    rtol=0.0,
                                    max_iter=25,
                                    max_time=Inf,
                                    history=true,
                                    kwargs...)

###############################################################################

a = 1e-8
ticks = [-1e4, -1e3, -1e2, -1e1, 0., 1e-4, 1e-3, 1e-2, 1e-1]

ytick_positions = asinh.(ticks ./ a)
# ytick_labels = [string(t) for t in ticks]

superscripts = Dict(
    '-' => '⁻', '0' => '⁰', '1' => '¹', '2' => '²',
    '3' => '³', '4' => '⁴', '5' => '⁵', '6' => '⁶',
    '7' => '⁷', '8' => '⁸', '9' => '⁹'
)

sci_label(t) = t == 0 ? "0" :
    (t < 0 ? "−" : "") * "10" *
    join(superscripts[c] for c in string(round(Int, log10(abs(t)))))

ytick_labels = sci_label.(ticks)

plt = plot(title="2d Quadratic",
            xlabel="Iteration",
            ylabel="Function Value",
            legend=:topright,
            yticks=(ytick_positions, ytick_labels))

# R-SFN Perturbation
solver_stats = solver(copy(x0), quadratic, AutoEnzyme(); eigenstep=true)

show(solver_stats)
println()

plot!(plt, asinh.(solver_stats.function_values / a), w=3, label="R-SFN (eigenstep)", c=2, marker=:circle)

# R-SFN No perturbation
solver_stats = solver(copy(x0), quadratic, AutoEnzyme(); eigenstep=false)

show(solver_stats)
println()

plot!(plt, asinh.(solver_stats.function_values / a), w=3, label="R-SFN (no eigenstep)", c=3, marker=:hex)

# ARC
solver_stats = arc!(copy(x0), quadratic, AutoEnzyme(); atol=1e-5, rtol=0.0, max_iter=25, max_time=Inf, history=true)

show(solver_stats)
println()

plot!(plt, asinh.(solver_stats.function_values / a), w=3, label="ARC", c=1, marker=:diamond)

savefig("logs/figures/Quadratic.pdf")
