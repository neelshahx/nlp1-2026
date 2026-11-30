#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=slurm-nli-%j.out

# Submit from the folder that contains generate_nli.py. Any options after the
# script name are passed straight to generate_nli.py:
#   sbatch generate-nli.sh --framing mc --instruction defined --k 1
#   sbatch generate-nli.sh --decoding sample --temperature 0.7 --num_samples 5
#   sbatch generate-nli.sh --model_name llama-3b-instruct --cot

date '+[%H:%M:%S-%d/%m/%y]'

# Load the SAME modules you used to create the venv (check with: module avail Python),
# then activate the venv. CHANGE these to match your setup.
module purge
module load 2025
module load Python/3.12.3-GCCcore-13.3.0
source "${HOME}/venvs/nlp1/bin/activate"

# Run in the folder sbatch was called from, so relative paths (data/, predictions/) work
cd "${SLURM_SUBMIT_DIR}"
python3 generate_nli.py "$@"

date '+[%H:%M:%S-%d/%m/%y]'
