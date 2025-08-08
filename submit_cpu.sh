#!/bin/bash
#SBATCH --partition=general
#SBATCH --job-name=gnn_sanity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --export=ALL,FRAMEWORK=dgl,ENV_NAME=nba-gnn

module load anaconda || module load miniconda || module load python || true
source activate "$ENV_NAME" || conda activate "$ENV_NAME"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS

mkdir -p logs

# Node diagnostics
python hpc_bootstrap.py --diagnose

# Tiny CPU-only GNN training (sanity)
python hpc_bootstrap.py --sanity-train --framework "$FRAMEWORK" --threads "$OMP_NUM_THREADS"
