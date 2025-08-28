### A Pluto.jl notebook ###
# v0.20.13

using Markdown
using InteractiveUtils

# ╔═╡ 617d77b4-e839-11ef-2516-6facf7df0168
begin
	using LinearAlgebra
	# using QuasiNewton: lanczos
	# using Plots
end

# ╔═╡ 105ba320-fc73-4c3b-8afa-c356548b39bb
include("../QuasiNewton.jl/src/lanczos.jl")

# ╔═╡ a1f10008-09d5-44d0-9d35-c2c3fa7dc9fc
#Lanczos proc
function lfa_res(A, b, k; λ=1e-2)
	Q, T, βkp1 = lanczos(A, b, k)

	β = norm(b)

	q1 = Q[:,1]
	qkp1 = Q[:,k+1]
	Qk = Q[:,1:k]

	x = β*Qk*(sqrt(T*T+λ*I)\I[1:k,1]) #LFA solution

	E = eigen(T)

	z = dot(E.vectors[k,:], inv.(sqrt.(E.values.^2 .+ λ)).*E.vectors[1,:])

	r1 = b-sqrt(A*A+λ*I)*x #True residual
	r2 = -β*βkp1*z*qkp1 #Estimated residual
	
	println("True Residual: ", round(norm(r1), digits=10))
	println("Estimated Residual: ", round(norm(r2), digits=10))
	# println("Matrix Residual: ", round(norm(A*Qk-Qk*Tk), digits=5), '\n')
	
	return norm(r1-r2)
end

# ╔═╡ 302de11b-b418-420a-be77-c8e83cea84cb
begin
	n = 20
	b = randn(n)
	D = Diagonal(5 .^ range(0,3,n))
	Q, _ = qr(randn(20,20))
	A = Hermitian(Q*D*Q')
end

# ╔═╡ c22560dc-b2e9-41ee-9db3-55634e809f43
lfa_res(A, b, 15, λ=1000)

# ╔═╡ 60e96664-657d-47c5-855f-1bcdbe02eda3
# ╠═╡ disabled = true
#=╠═╡
for i=1:20
	lfa_res(A, b, i)
end
  ╠═╡ =#

# ╔═╡ 79642413-54a5-4ce8-b0a2-0e80bb4f0201
# ╠═╡ disabled = true
#=╠═╡
begin
	res(x) = lfa_res(A, b, x)
	plot(res.(range(1,20)), yaxis=:log, label=nothing)
end
  ╠═╡ =#

# ╔═╡ 3f091589-eebd-4b98-a8ba-3f1eab5535b8
# ╠═╡ disabled = true
#=╠═╡
begin
	d = zeros(n)
	d[1:10] = 5 .^ range(0,3,10)
	Q2, _ = qr(randn(20,20))
	A2 = Hermitian(Q2*Diagonal(d)*Q2')
	eigvals(A2)
end
  ╠═╡ =#

# ╔═╡ d6614a18-90d3-4837-83c9-b7c047448c2a
# ╠═╡ disabled = true
#=╠═╡
begin
	plot([lfa_res(A2, b, x) for x in range(1,20)], yaxis=:log, label=nothing)
end
  ╠═╡ =#

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.11.6"
manifest_format = "2.0"
project_hash = "ac1187e548c6ab173ac57d4e72da1620216bce54"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.1.1+0"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.11.0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.27+1"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.11.0+0"
"""

# ╔═╡ Cell order:
# ╠═617d77b4-e839-11ef-2516-6facf7df0168
# ╠═105ba320-fc73-4c3b-8afa-c356548b39bb
# ╠═a1f10008-09d5-44d0-9d35-c2c3fa7dc9fc
# ╠═302de11b-b418-420a-be77-c8e83cea84cb
# ╠═c22560dc-b2e9-41ee-9db3-55634e809f43
# ╠═60e96664-657d-47c5-855f-1bcdbe02eda3
# ╠═79642413-54a5-4ce8-b0a2-0e80bb4f0201
# ╠═3f091589-eebd-4b98-a8ba-3f1eab5535b8
# ╠═d6614a18-90d3-4837-83c9-b7c047448c2a
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
