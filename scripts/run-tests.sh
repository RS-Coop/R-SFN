#!/bin/bash
#SBATCH --time=05:00:00
#SBATCH --job-name=rsfn_efficiency
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --no-requeue
#SBATCH --partition=blanca-appm
#SBATCH --account=blanca-appm
#SBATCH --qos=blanca-appm-student

ROOT=/projects/cosi1728/R-SFN
EXPERIMENT=core/cutest.jl

module purge
module load julia/1.8.1

julia --project=$ROOT/ --threads=auto -- $ROOT/$EXPERIMENT
julia --project=$ROOT/ --threads=auto -- $ROOT/core/plot.jl

