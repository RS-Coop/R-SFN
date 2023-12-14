#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --job-name=rsfn
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --no-requeue
#SBATCH --partition=blanca-appm
#SBATCH --account=blanca-appm
#SBATCH --qos=blanca-appm-student

#Memory should be total memory for all cpus

ROOT=/projects/cosi1728/R-SFN

module purge
module load gcc
# module load julia/1.8.1

echo "Running cutest.jl"
julia --project=$ROOT --heap-size-hint=4G -- $ROOT/core/cutest.jl
echo "Finished"