#!/bin/bash
#SBATCH --time=06:00:00
#SBATCH --job-name=rsfn
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --partition=blanca-appm
#SBATCH --account=blanca-appm
#SBATCH --qos=blanca-appm-student

# ROOT=/projects/cosi1728/R-SFN

# module purge
# module load julia/1.8.1

# echo "Running rosenbrock.jl"
# julia --project=$ROOT --threads=auto -- $ROOT/core/rosenbrock.jl

# echo "Running michalewicz.jl"
# julia --project=$ROOT --threads=auto -- $ROOT/core/michalewicz.jl\

# echo "Running cutest.jl"
# # julia --project=$ROOT --threads=auto -- $ROOT/core/cutest.jl

# echo "Plotting"
# julia --project=$ROOT --threads=auto -- $ROOT/core/plot.jl


ROOT=/projects/cosi1728/R-SFN
JULIA=/curc/sw/julia/1.8.1/bin/julia

module purge
module load julia

#echo "Running rosenbrock.jl"
#julia --project=$ROOT --threads=auto -- core/rosenbrock.jl

echo "Running michalewicz.jl"
srun $JULIA --project=$ROOT --threads=auto -- $ROOT/core/michalewicz.jl

# echo "Running cutest.jl"
# srun $JULIA --project=$ROOT --threads=auto -- $ROOT/core/cutest.jl

srun $JULIA --project=$ROOT --threads=auto -- $ROOT/core/plot.jl
