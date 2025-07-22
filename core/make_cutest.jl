#=
Adapted from https://github.com/JuliaSmoothOptimizers/AdaptiveRegularization.jl/blob/main/paper/make_problem_cutest_list.jl
=#

using CUTEst

p = CUTEst.select_sif_problems(contype="unc")
p_small = CUTEst.select_sif_problems(contype="unc", max_var=100)
p_medium = CUTEst.select_sif_problems(contype="unc", min_var=101, max_var=10000)
p_large = CUTEst.select_sif_problems(contype="unc", min_var=10001)

problems = Dict("full"=>p, "small"=>p_small, "medium"=>p_medium, "large"=>p_large)

#Find all problems ending in NE and exclude
#Also exlcuding some problems that have weird behaviour due to HUGE values
exclude = ["S308NE", "COATINGNE", "DEVGLA2NE", "10FOLDTRLS", "SCURLY30", "SCURLY20", "SCURLY10"]

for (label, probs) in problems

    probs = setdiff(probs, exclude)

    #write full problem set
    open("core/data/cutest_$label.dat", "w") do io
        for name in probs
            write(io, name * "\n")
        end
    end

end