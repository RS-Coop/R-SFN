### A Pluto.jl notebook ###
# v0.19.9

using Markdown
using InteractiveUtils

# ╔═╡ 38b8ef1e-103e-11ed-0d90-7b90c63ec7c1
begin
	using Pkg
	Pkg.activate(".")
	include("functions.jl")
	using RSFN
	using Plots
end

# ╔═╡ d6b40543-b172-43f0-8935-54e044b0e9d7
begin
	labels = ["R-SFN", "Newton", "GD"]
	dim = 10
	maxIter = 15

	fval = zeros((maxIter, 3));
end

# ╔═╡ 3fe6dad7-c28b-434b-81f5-d3dae0a4b5e3
begin
	opt = RSFNOptimizer(dim, M=1, quad_order=150)
	fval[:,1]  = minimize!(opt, zeros(dim), rosenbrock, itmax=maxIter)
	
	fval[:,2] = newton!(zeros(dim), rosenbrock, itmax=maxIter)
	
	fval[:,3] = gradient_descent!(zeros(dim), rosenbrock, itmax=maxIter, α=1e-3)
end

# ╔═╡ b1aa0ec2-3a6b-4f41-88f0-ba340c20ca42
begin
	plot(collect(1:maxIter), fval,
			xlabel="Iteration",
			ylabel="Function Value",
			w=3,
			label=reshape(labels, 1, 3),
			legend=:bottomright,
			yaxis=:log)
end

# ╔═╡ 83b106b8-b445-41cc-96ef-e573e43ab411
fval[maxIter,1]

# ╔═╡ dc9c0414-cfae-4211-a4f8-19fbd2121d6d
rosenbrock(zeros(dim))

# ╔═╡ Cell order:
# ╠═38b8ef1e-103e-11ed-0d90-7b90c63ec7c1
# ╠═d6b40543-b172-43f0-8935-54e044b0e9d7
# ╠═3fe6dad7-c28b-434b-81f5-d3dae0a4b5e3
# ╠═b1aa0ec2-3a6b-4f41-88f0-ba340c20ca42
# ╠═83b106b8-b445-41cc-96ef-e573e43ab411
# ╠═dc9c0414-cfae-4211-a4f8-19fbd2121d6d
