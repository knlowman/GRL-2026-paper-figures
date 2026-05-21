#!/bin/bash
#SBATCH --job-name=SLA_members
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-4
#SBATCH --output=SLA_logs/SLA_%A_%a.out
#SBATCH --error=SLA_logs/SLA_%A_%a.err

module load miniforge

source /app/conda/miniforge/etc/profile.d/conda.sh
conda activate knl-py311-jupyter

echo "Running ensemble index ${SLURM_ARRAY_TASK_ID}"
echo "Python path: $(which python)"
echo "Conda env: ${CONDA_DEFAULT_ENV}"

python -u compute_SLA_p10_pow.py --ens-idx ${SLURM_ARRAY_TASK_ID}
