### A Pluto.jl notebook ###
# v0.20.13

using Markdown
using InteractiveUtils

# ╔═╡ be4219cc-4ec4-11f0-3a2d-531fbe2751a9
begin
	using LinearAlgebra
	using Krylov
end

# ╔═╡ c57f1371-2ca9-45c5-9168-4171b92d9f93
begin
	n = 100
	Q, _ = qr(randn(100,100))
	d = 1:n

	A = Q*Diagonal(d)*Q'

	b = randn(n)
end

# ╔═╡ 8faa87b9-178d-48b2-b8cd-c762ba90ba4c
#Lanczos proc
function lfa(A, b, k, λ)
	Q, β, T = hermitian_lanczos(A, b, k)

	q1 = Q[:,1]
	qkp1 = Q[:,k+1]
	Qk = Q[:,1:k]
	
	Tk = SymTridiagonal(Matrix(T[1:k,:]))
	βkp1 = T[k+1,k]

	E = eigen(Tk)

	#Estimate residual
	z = dot(E.vectors[k,:], pinv.(sqrt.(E.values .^2 .+ λ)).*E.vectors[1,:])
	r = -β*βkp1*z*qkp1

	#Compute solution
	x = β*Qk*E.vectors*((pinv.(sqrt.(E.values .^2 .+ λ)) .- pinv(sqrt(λ))).*E.vectors[1,:])
	x .+= pinv(sqrt(λ))*b
	
	return x, r
end

# ╔═╡ ea6ca486-c6bd-4299-aa06-3fa4ba730a24
x0, r0 = lfa(A, b, 5, 1e-4)

# ╔═╡ af8a2d61-c478-466f-913a-0f08af0fa8ed
norm(r0)

# ╔═╡ d89b4610-7ff9-4d09-880f-d6e97971f49b
norm(b - sqrt(A*A + 1e-2I)*x0)

# ╔═╡ 71e49b72-aa5f-445a-a670-04004e17c4e3
x1, r1 = lfa(A, r0, 5, 1e-4)

# ╔═╡ 7ae55397-22cd-43aa-834b-4bde717f766a
norm(b-A*(x0+x1))

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
Krylov = "ba0b0d4f-ebba-5204-a429-3ac8c609bfb7"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"

[compat]
Krylov = "~0.10.1"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.11.5"
manifest_format = "2.0"
project_hash = "8c9ba65789b8dd6f36dade1577ba689bd1b92d2c"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.1.1+0"

[[deps.Krylov]]
deps = ["LinearAlgebra", "Printf", "SparseArrays"]
git-tree-sha1 = "b94257a1a8737099ca40bc7271a8b374033473ed"
uuid = "ba0b0d4f-ebba-5204-a429-3ac8c609bfb7"
version = "0.10.1"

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

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.11.0"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.7.0+0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.11.0+0"
"""

# ╔═╡ Cell order:
# ╠═be4219cc-4ec4-11f0-3a2d-531fbe2751a9
# ╠═c57f1371-2ca9-45c5-9168-4171b92d9f93
# ╠═8faa87b9-178d-48b2-b8cd-c762ba90ba4c
# ╠═ea6ca486-c6bd-4299-aa06-3fa4ba730a24
# ╠═af8a2d61-c478-466f-913a-0f08af0fa8ed
# ╠═d89b4610-7ff9-4d09-880f-d6e97971f49b
# ╠═71e49b72-aa5f-445a-a670-04004e17c4e3
# ╠═7ae55397-22cd-43aa-834b-4bde717f766a
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
