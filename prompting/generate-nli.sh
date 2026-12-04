#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=slurm-nli-%j.out

# Submit from prompting/; options are passed to generate_nli.py

date '+[%H:%M:%S-%d/%m/%y]'

module purge
module load 2025
module load Python/3.12.3-GCCcore-13.3.0
source "${HOME}/venvs/nlp1/bin/activate"

cd "${SLURM_SUBMIT_DIR}"
python3 generate_nli.py "$@"

date '+[%H:%M:%S-%d/%m/%y]'
