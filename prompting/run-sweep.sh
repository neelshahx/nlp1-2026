#!/bin/bash
# Submits the experiments in three stages. Run from the folder containing generate_nli.py.
#
#   bash run-sweep.sh 1                          # framing x instruction (6 jobs)
#   bash run-sweep.sh 2 <framing> <instruction>  # everything else, on the best prompt (21 jobs)
#   bash run-sweep.sh 3 <options...>             # best configuration on Llama 3.2 3B (1 job)
#
# Examples:
#   bash run-sweep.sh 2 mc defined
#   bash run-sweep.sh 3 --framing mc --instruction defined --k 2

S="sbatch generate-nli.sh"
STAGE=$1

case "$STAGE" in
  1)
    # Framing x instruction, 0-shot, greedy
    for framing in mc yesno; do
      for instr in minimal defined expert; do
        $S --framing $framing --instruction $instr
      done
    done
    ;;

  2)
    FR=$2; IN=$3
    if [ -z "$FR" ] || [ -z "$IN" ]; then
      echo "Usage: bash run-sweep.sh 2 <mc|yesno> <minimal|defined|expert>"; exit 1
    fi
    P="--framing $FR --instruction $IN"

    # Label scoring instead of generating text
    $S $P --decoding score

    # Number of demonstrations per class (3 seeds = 3 different demo sets each)
    for k in 1 2 3; do
      for seed in 0 1 2; do
        $S $P --k $k --seed $seed
      done
    done

    # Order of demonstrations (k=2, so 6 demos); interleaved is covered above
    for order in grouped shuffled; do
      for seed in 0 1 2; do
        $S $P --k 2 --order $order --seed $seed
      done
    done

    # Sampling temperature (1 sample), then self-consistency (majority of 5)
    for t in 0.3 0.7 1.0; do
      $S $P --decoding sample --temperature $t
    done
    $S $P --decoding sample --temperature 0.7 --num_samples 5

    # Chain of thought: greedy, and with self-consistency
    $S $P --cot
    $S $P --cot --decoding sample --temperature 0.7 --num_samples 5
    ;;

  3)
    shift
    if [ $# -eq 0 ]; then
      echo "Usage: bash run-sweep.sh 3 --framing ... --instruction ... [--k ...]"; exit 1
    fi
    $S --model_name llama-3b-instruct "$@"
    ;;

  *)
    echo "Usage: bash run-sweep.sh 1 | 2 <framing> <instruction> | 3 <options...>"
    echo "Run the pilot first:  sbatch generate-nli.sh --folds 0 --limit 50"
    exit 1
    ;;
esac
