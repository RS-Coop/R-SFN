#!/bin/bash
#SBATCH --job-name=rsfn-cutest
#SBATCH --account=amath
#SBATCH --partition=cpu-g2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00

#Memory should be total memory for all cpus

module purge
module load gcc

echo "Running Rosenbrock and Michalewicz..."
julia --project -- core/rosenwicz.jl
echo "Finished"