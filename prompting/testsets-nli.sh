#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-testsets-%j.out

# Score one System on Dario's Test sets; submit from prompting/, options go to generate_nli.py.
# Optional first argument --sets "a b" overrides the default list.

date '+[%H:%M:%S-%d/%m/%y]'
module purge
module load 2025
module load Python/3.12.3-GCCcore-13.3.0
source "${HOME}/venvs/nlp1/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

SETS=../dario/robustness_sets
TESTSETS="snli-dev mnli-fiction mnli-telephone snli-tautology"
if [ "$1" = "--sets" ]; then TESTSETS=$2; shift 2; fi
for testset in ${TESTSETS}; do
    python3 generate_nli.py --input_path "${SETS}/${testset}.pkl" --output_path "../dario/predictions/${testset}" "$@" || exit 1
done
date '+[%H:%M:%S-%d/%m/%y]'
