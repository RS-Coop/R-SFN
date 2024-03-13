#!/bin/bash
#SBATCH --time=06:00:00
#SBATCH --job-name=rsfn
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --partition=blanca-appm
#SBATCH --account=blanca-appm
#SBATCH --qos=blanca-appm-student

ROOT=/projects/cosi1728/R-SFN

module purge
# module load julia/1.8.1

echo "Running rosenbrock.jl"
julia --project=$ROOT -- $ROOT/core/rosenbrock.jl
echo "Finished"

# echo "Running michalewicz.jl"
# julia --project=$ROOT -- $ROOT/core/michalewicz.jl
# echo "Finished"