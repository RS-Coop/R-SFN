#!/bin/bash
#SBATCH --time=08:00:00
#SBATCH --job-name=rsfn
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --account=ucb332_asc1
#SBATCH --qos=normal

ROOT=/projects/cosi1728/R-SFN

module purge
module load julia

# echo "Running rosenbrock.jl"
# julia --project=$ROOT --threads=auto -- $ROOT/core/rosenbrock.jl

# echo "Running michalewicz.jl"
# julia --project=$ROOT --threads=auto -- $ROOT/core/michalewicz.jl\

echo "Running cutest.jl"
julia --project=$ROOT --threads=$SLURM_CPUS_PER_TASK -- core/cutest.jl

# echo "Plotting"
# julia --project=$ROOT --threads=auto -- $ROOT/core/plot.jl
