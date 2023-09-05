using BenchmarkTools
using JLD2: save

using NNlib: logsigmoid, sigmoid
using MLJ: make_regression
using Statistics

include("methods.jl")

###############################################################################

function logistic_loss(x, y)
	return -sum(logsigmoid.(x.*y))
end

function accuracy(θ, X, y)
	return acc = sum(map(x -> x<0 ? -1 : 1, X*θ) .== y)/size(X,1)
end

function make_data(num_feat)
	num_obs = 10*num_feat
	X, y = make_regression(num_obs, num_feat; rng=42, as_table=false, binary=false, intercept=false, noise=1)
	y = map(x -> x<0 ? -1 : 1, y)

	f(w) = logistic_loss(X*w, y)

	return X, y, f
end

function log_hess(w, X, y)
	u = sigmoid.(-y.*(X*w))
	S = LA.Diagonal(u.*(ones(size(u,1))-u))
	return transpose(X)*S*X
end

###############################################################################

#Setup
features = collect(50:50:1000)
labels = ["R-SFN", "Newton (AD)", "SFN (AD)", "Newton (Matrix)", "SFN (Matrix)"]
methods = [eval_rsfn, eval_newton, eval_sfn, eval_newton, eval_sfn]
t_arr = zeros(size(features,1), size(labels,1))
m_arr = zeros(size(features,1), size(labels,1))

BenchmarkTools.DEFAULT_PARAMETERS.samples = 50
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 360
t_scale = 1e6
m_scale = (1024)^2

###############################################################################

#Benchmark
Threads.@threads for (i, feat) in collect(enumerate(features))
    X, y, f = make_data(feat)
    hess = w -> log_hess(w, X, y)

    for (j, method) in enumerate(methods)
        if j<4
            trial = method(f, feat)
        else
            trial = method(f, hess, feat)
        end

        t_arr[i,j] = mean(trial.times/t_scale)
        m_arr[i,j] = mean(trial.memory/m_scale)
    end
end

save_data = Dict("labels"=>labels,
                    "features"=>features,
                    "time"=>t_arr,
                    "memory"=>m_arr)

save("efficiency_data.jld2", save_data)
