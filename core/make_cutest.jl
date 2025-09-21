#=
Adapted from https://github.com/JuliaSmoothOptimizers/AdaptiveRegularization.jl/blob/main/paper/make_problem_cutest_list.jl
=#

using CUTEst

#Sizes
p = CUTEst.select_sif_problems(contype="unc")
p_small = CUTEst.select_sif_problems(contype="unc", max_var=100)
p_medium = CUTEst.select_sif_problems(contype="unc", min_var=101, max_var=10000)
p_large = CUTEst.select_sif_problems(contype="unc", min_var=10001)

problems = Dict("full"=>p, "small"=>p_small, "medium"=>p_medium, "large"=>p_large)

#Exclude some problems
exclude = ["S308NE", "COATINGNE", "DEVGLA2NE"] #Ending in NE, see email from Orban, they have another variant
push!(exclude, "10FOLDTRLS", "SCURLY30", "SCURLY20", "SCURLY10") #Weird behaviour due to HUGE values
push!(exclude, "MUONSINELS") #One dimensional problem, which doesn't work with Lanczos and isn't that interesting

#Make test sets
for (label, probs) in problems

    probs = setdiff(probs, exclude)

    #write full problem set
    open("core/data/cutest_$label.dat", "w") do io
        for name in probs
            write(io, name * "\n")
        end
    end

end