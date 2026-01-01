#!/bin/bash
#SBATCH --job-name=rsfn-cutest
#SBATCH --account=amath
#SBATCH --partition=cpu-g2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=512G
#SBATCH --time=24:00:00

#Memory should be total memory for all cpus

module purge
module load gcc

echo "Running cutest.jl"
julia -p 128 --project=./ --heap-size-hint=4G -- core/cutest.jl
echo "Finished"