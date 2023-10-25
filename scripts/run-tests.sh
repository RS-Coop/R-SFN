#!/bin/bash
#SBATCH --time=05:00:00
#SBATCH --job-name=rsfn
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --no-requeue
#SBATCH --partition=blanca-appm
#SBATCH --account=blanca-appm
#SBATCH --qos=blanca-appm-student

ROOT=/projects/cosi1728/R-SFN/core

module purge
module load julia/1.8.1

julia --project=$ROOT/ --threads=auto -- $ROOT/rosenbrock.jl
julia --project=$ROOT/ --threads=auto -- $ROOT/michalewicz.jl
# julia --project=$ROOT/ --threads=auto -- $ROOT/cutest.jl
julia --project=$ROOT/ --threads=auto -- $ROOT/plot.jl

