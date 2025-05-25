using FastGaussQuadrature: gausslaguerre
using Plots

function error(c)::Float64
    nodes, weights = gausslaguerre(31, 0.0, reduced=true)

    @. weights = (2*c/pi)*weights*exp(nodes)
    @. nodes = c^2*nodes^2

    λ = 1.0

    return abs(sum(weights .* inv.(nodes .+ λ^2)) - 1/λ)
end

c = 10.0 .^ (collect(0.0:0.5:3.0))

eplot = plot(xlabel="c",
                ylabel="Error",
                # yaxis=:log,
                legend=false)

e = error.(c)
println(e)

plot!(eplot, c, e)
savefig("error.pdf")