#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-ft-%j.out

# Train one LoRA adapter, then score it on the 5 evaluation samples with the constrained (label-scoring) decoder.

date '+[%H:%M:%S-%d/%m/%y]'
module purge
module load 2025
module load Python/3.12.3-GCCcore-13.3.0
source "${HOME}/venvs/nlp1/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv

read MODEL RUN < <(python3 finetune_nli.py "$@" --print_name)
python3 finetune_nli.py "$@" || exit 1
date '+[%H:%M:%S-%d/%m/%y]'

python3 generate_nli.py --model_name "${MODEL}" --adapter_path "lora/${RUN}/adapter" --tag "lora-${RUN#${MODEL}_}" \
    --framing yesno --instruction expert --decoding score ${EVAL_ARGS}
date '+[%H:%M:%S-%d/%m/%y]'
