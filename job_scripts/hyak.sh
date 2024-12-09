#!/bin/bash
#SBATCH --job-name=rsfn-cutest
#SBATCH --account=amath
#SBATCH --partition=cpu-g2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00

#Memory should be total memory for all cpus

module purge
module load gcc
module load julia

echo "Running cutest.jl"
julia --project=./ --heap-size-hint=4G -- core/cutest.jl
echo "Finished"