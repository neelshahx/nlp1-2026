# Project 3 deck: ledger

Script: `project3.md`. Build: `build_project3.py` (not yet written). Owned by the slide work; prune freely.

## Data still to land

- S1: Llama-3.2-1B-Instruct, framing × instruction, 0-shot greedy, 5 folds (stage 1; you run the first job by hand)
- S2: Llama-1B rerun of Emil's demonstrations / decoding / CoT grid (stage 1)
- S3: LoRA sweep, Qwen-0.5B: r {4,16,64} × N {1k,10k,50k} × 2 seeds; target modules at best r (stages 2–3)
- S3: resources per LoRA config: trainable params, peak GPU memory, train time, SBU (stages 2–3)
- S3: best LoRA settings retrained on Llama-1B (after stage 3)
- S3: constrained decoder vs greedy generation for the best LoRA (stage 3)
- S4: paraphrase test set built from snli-dev (600); hand-check of 50 items; share of words changed (stage 5)
- S4: every system on snli-dev, mnli-fiction, mnli-telephone, paraphrase (stage 5; Dario's harness)
- S5: tautology test set ("and true is true") built from snli-dev (stage 5)
- S5: accuracy vs coverage (abstention flag) per test set, best LoRA (stage 5)
- S6: best system once on the full SNLI test set (9,824 pairs), with error bars (stage 5)
- S6: P1/P2 rows on all test sets (Dario's `predict_p2_ood.py`), and resource figures per system

## Checks

- S1: "5-fold cross-validation" wording: nothing is trained, so the folds are 5 disjoint evaluation samples. Reword on slide.
- S1: yes/no/maybe + expert fold std .003 is well under the ~.017 expected from 600 items alone; don't present it as "more stable".
- Oral prep citations from memory, to verify: Robinson & Wingate 2023 (symbol binding), Zhao et al. 2021 (recency bias), (Wei et al. 2022 verified from papers/13, 2026-12-04).
- Number format: accuracy / F1 as .770; shares, recall, precision as % (user request 2026-12-04).
- All: decide whether Dario's error bars or fold std is the uncertainty shown on each table (fold std for CV folds; resampling error bars for test sets).

## Dropped

- Third MNLI split (validation_mismatched, 3,000 pairs): replaced by Dario's mnli-fiction / mnli-telephone (600 each).
- HANS: binary labels complicate comparison; Naik tautology test chosen instead.
- Growing test sets to 1,000 items: revisit only if key systems land within ~2 points.

## Corrections already applied (don't reintroduce)

- S1: "entailment predictions 42–47 vs 143" was fold 0 only. Across folds: letters + defined 33–42, letters + expert 47–61, letters + minimal 143–157 (per 200 true entailments per fold).
- S1: "everyday answer words beat letters by 14–20 points with every instruction" is wrong for the minimal instruction: gap is 4.3 points (per fold +1.7 to +6.7). Defined +18.7, expert +19.9. Yes/no/maybe still wins on every fold for every instruction.
- S2: Emil's "order effect consistent with recency bias" is within the ±.02 spread: on slide as a tie; recency bias only in oral prep as a possible reading.
- S2: Emil's 9-demo neutral F1 .43 was one seed; pooled over 3 seeds it is .44.
