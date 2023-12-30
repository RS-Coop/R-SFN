#=
Adapted from https://github.com/JuliaSmoothOptimizers/AdaptiveRegularization.jl/blob/main/paper/make_problem_cutest_list.jl
=#

using CUTEst

problems = CUTEst.select(contype = "unc")
problems_small = CUTEst.select(contype = "unc", max_var=100)

#find all problems ending in NE and exclude
exclude = problems[findall(x -> occursin(r"NE\b", x), problems)]

problems = setdiff(problems, exclude)
problems_small = setdiff(problems_small, exclude)

#write full problem set
open("core/data/cutest.dat", "w") do io
    for name in problems
        write(io, name * "\n")
    end
end

#write small problem set
open("core/data/cutest_small.dat", "w") do io
    for name in problems_small
        write(io, name * "\n")
    end
end