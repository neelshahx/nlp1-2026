# Project 3: LLMs for SNLI (script)

Deck is generated from this file; edit here, never in Keynote. Missing values are `[ ]` (render as TBD). Ledger: `project3-ledger.md`.

Audience: course examiners and TAs; they know NLI, SNLI, the tutorial and our P1/P2 decks.
Budget: at most 5 bullets and 2 tables/figures (or an example prompt/response) per slide.

Title slide: **LLMs for SNLI** · Project 3 · Dario, Emil, Neel · NLP1 2026 · Code: https://github.com/neelshahx/nlp1-2026/tree/main/prompting

## Slide 1: Prompt wording mostly shifts which label the LLM prefers

**Bullets**

- We prompt frozen, instruction-tuned LLMs zero-shot with greedy decoding, no training: Qwen2.5-0.5B-Instruct (the tutorial's model) and Llama-3.2-1B-Instruct (a second family of similar size). Each prompt is scored on 5 disjoint, class-balanced samples of 600 SNLI pairs; the spread across samples is our uncertainty.
- Asking for an everyday answer word (Yes / No / Maybe) beats asking for a letter (A / B / C) on all 15 sample × instruction comparisons, by 4 points with the minimal instruction and by 19–20 with the other two.
- Letters fail through a label preference, not through misunderstanding: with the minimal instruction the model answers C (contradiction, the last option) 52% of the time against 33% true, and 568 of 1,000 neutrals become C.
- Spelling out label definitions pushes the preference further: C rises to 63% of answers and entailment recall falls from 67% to 18%, while entailment precision stays at 95%. The model got more cautious about "entailment", not better at NLI.
- The best prompt wins the same way: the "expert" instruction (premise = a photo caption) makes the model say "Yes" more, raising entailment recall from 47% to 74% at similar precision (93% → 88%), for .770 overall. The next question is whether demonstrations, sampling or chain of thought move it beyond label preference.

**On slide (short)**

- Frozen LLMs, zero-shot, greedy; 5 samples × 600 balanced SNLI pairs
- Yes / No / Maybe beats A / B / C in all 15 comparisons, by 4 to 20 points
- Letters over-use the last option: C for 52% of answers (33% true)
- Label definitions push C to 63%: entailment recall 67% → 18%
- Expert wording adds "Yes": entailment recall 47% → 74%, best at .770

**Table: accuracy by framing and instruction (0-shot, greedy; mean ± std over 5 samples)**

| Instruction | Qwen A/B/C | Qwen Yes/No/Maybe | Llama A/B/C | Llama Yes/No/Maybe |
|---|---|---|---|---|
| minimal (task only) | .667 ± .016 | .710 ± .015 | [ ] | [ ] |
| label definitions | .479 ± .002 | .666 ± .021 | [ ] | [ ] |
| expert (photo scene) | .571 ± .016 | .770 ± .003 | [ ] | [ ] |

*Caption:* Yes / No / Maybe scores higher than A / B / C for every instruction; the instruction mostly moves which label the model leans toward.

**Example (right column): the best prompt and a response**

```
System: You are an expert annotator for natural language inference.
        The premise describes a scene in a photo. Answer Yes if the
        hypothesis is definitely true of that scene, No if it is definitely
        false, and Maybe if it might be true.
        Respond with only one word: Yes, No or Maybe.

User:   Premise: Girl in white shirt blowing bubbles in dark room.
        Hypothesis: Birthday girl cutting her birthday cake
        Is the hypothesis true given the premise?
        Answer:

Qwen:   No            (gold: contradiction ✓)
```

*Caption:* The expert instruction frames SNLI the way its annotators saw it: a caption of a photo.

**Sources** (recomputed 2026-12-04 from `records` in each `fold-*.json`)

- `prompting/predictions/snli/qwen-0.5b-instruct_{mc,yesno}_{minimal,defined,expert}_k0_greedy_seed0/fold-{0..4}.json`
- Framing gaps per fold (yes/no/maybe − letters): minimal +.058 +.017 +.022 +.053 +.067; defined +.180 +.160 +.210 +.202 +.183; expert +.187 +.187 +.187 +.217 +.220.
- Confusion counts summed over 5 folds (rows = gold E/N/C, columns = predicted E/N/C/unparseable):
  - letters, minimal: E 671/210/95/24 · N 58/369/568/5 · C 18/22/960/0 → C answers 1,563 of 3,000
  - letters, definitions: E 179/641/180/0 · N 8/271/721/0 · C 1/13/986/0 → C answers 1,887 of 3,000
  - letters, expert: E 189/779/32/0 · N 48/607/345/0 · C 27/56/917/0
  - words, minimal: E 470/520/10/0 · N 28/860/112/0 · C 5/195/800/0
  - words, definitions: E 427/559/14/0 · N 27/808/165/0 · C 4/234/762/0
  - words, expert: E 740/243/17/0 · N 87/739/174/0 · C 12/156/832/0
- Example prompt: `example_prompt` field and record 3 of `..._yesno_expert_k0_greedy_seed0/fold-0.json`.
- Llama: [ ] (stage 1).

**Oral prep** (background for the day; not on the slide)

*What was run.* Every run on this slide is zero-shot (k = 0: no worked examples in the prompt) with greedy decoding (always take the most likely next token). Few-shot, sampling and chain of thought are on slide 2. Six prompts = 2 framings × 3 instructions; each scored on all 3,000 pairs.

*Why frozen, instruction-tuned models.* "Frozen" = weights untouched; only the input text and the answer-reading step vary. "Instruct" = the model was further trained to follow instructions in a chat format, which is why "Respond with only one word" works; a base model would just continue the text. Qwen2.5-0.5B is the tutorial's model and cheap enough for ~28 configurations × 3,000 pairs. Llama-3.2-1B is the second family the assignment asks for, kept at a similar size.

*The three instructions* (Emil's `prompting/nli_prompts.py`). All end with "Respond with only the letter (A, B or C)." or "Respond with only one word: Yes, No or Maybe."
- minimal, letters: "Given a premise and a hypothesis, classify their relationship. The options are: (A) entailment, (B) neutral, (C) contradiction."
- minimal, words: "Given a premise and a hypothesis, say whether the hypothesis is true."
- definitions, letters: "(A) entailment: if the premise is true, the hypothesis must also be true. (B) neutral: the hypothesis might be true or false; the premise does not say. (C) contradiction: if the premise is true, the hypothesis must be false."
- definitions, words: "Answer Yes if the hypothesis must be true given the premise, No if it must be false given the premise, and Maybe if the premise does not tell us either way."
- expert, letters: "You are an expert annotator for natural language inference. The premise describes a scene in a photo. Judge whether the hypothesis is definitely true of that scene (A) entailment, might be true (B) neutral, or is definitely false (C) contradiction."
- expert, words: same opening, then "Answer Yes if the hypothesis is definitely true of that scene, No if it is definitely false, and Maybe if it might be true."
The user turn is always "Premise: … / Hypothesis: … / (words only: Is the hypothesis true given the premise?) / Answer:".

*How the samples were built.* Emil's `prepare_snli_cv.py` splits SNLI train into 5 folds and draws 200 pairs per label from each (600 per fold, 3,000 total, no overlap). Few-shot demonstrations come from a separate pool from the other folds, so a demonstration is never a test item. The code calls them "folds", but nothing is trained, so this is not cross-validation; they are 5 independent samples. Class balance makes chance exactly 1/3 and stops a model from scoring well by favouring a common label.

*Why the spread across samples is the right uncertainty.* Greedy decoding is deterministic, so the only randomness is which items were drawn. Treat each item as a coin flip: correct with probability p (the model's accuracy on all of SNLI train). Accuracy on n items is the average of n such flips; if the items are independent, Var(average) = p(1 − p) / n (variance of one flip is p(1 − p); averaging n independent flips divides it by n). For p = .77, n = 600: sqrt(.77 × .23 / 600) ≈ .017. Refinements: (a) sampling is per label, 200 each, which gives Var = (1/9) × sum_c p_c(1 − p_c) / 200 ≈ .017² for the expert prompt, the same in practice; (b) drawing 600 of ~550k without replacement changes nothing (correction factor sqrt(1 − 600/550k) ≈ 1); (c) SNLI reuses each premise for about 3 hypotheses; if two items share a premise their errors are correlated, which would make the true spread slightly larger. Observed fold spreads (.015–.021) match .017, except the expert prompt's .003, which is luck.

*Why letters lose.* The confusion counts show letters over-predict C, the last option. Two explanations fit and our data cannot separate them: position bias (small models favour the last listed option) and weak "symbol binding" (mapping a meaning onto an arbitrary letter and back; Robinson & Wingate, 2023, ICLR, "Leveraging Large Language Models for Multiple Choice Question Answering"; citation from memory, verify). Words avoid both: the answer is the meaning, in phrasing the model has seen often. A control that would separate them: reorder the options (C = entailment) and see whether the bias follows the letter or the label.

*Why definitions hurt.* With definitions, true entailments mostly become B (641 of 1,000) and true neutrals mostly become C (721), so everything shifts one step toward C. Plausible reading (speculative): "must also be true" sets a bar of certainty that few SNLI entailments meet for a 0.5B model, so it hedges. Precision for A stays high (.95): when it does say A it is right; it just says it rarely.

*Why expert wins.* With words, the minimal instruction sends half the true entailments to "Maybe" (520 of 1,000). The expert instruction, which tells the model the premise is a photo caption (how SNLI was annotated), cuts that to 243, so entailment recall rises .47 → .74. Again a change in label preference, now in the helpful direction.

*Unparseable answers.* Only letters + minimal had any: 29 of 3,000 ("A (A)" ×21, "A," ×5, "A, B" ×2, "A (B)" ×1), counted as wrong. Most are clearly "A": the parser was strict, not the model confused. Counting them all as correct would add at most about 1 point (.667 → ~.677); no conclusion changes.

*Selection caveat.* The best prompt was picked on these same 3,000 items, so .770 is slightly optimistic. The untouched test sets on slides 4–6 (snli-dev, MNLI) give the fair comparison. SNLI is public, so pretraining contamination cannot be ruled out.

**Likely follow-ups**

- *Why such small models?* Each prompt configuration is 3,000 generations and we ran ~28; the assignment also asks to keep a similar size when switching family.
- *Is the framing gain real?* Words win on every one of the 15 paired comparisons; the smallest gap is +1.7 points.
- *Is .770 good?* Similar to our P2 single models in CV (GRU .759), but on different items; the fair comparison is on the shared test sets (slide 6).
- *Why not tune the parser?* It affects ≤ 1% of answers and ≤ 1 point; we report it rather than hide it.

## Slide 2: Every extra on top of zero-shot hurt, by shifting labels or adding noise

**Bullets**

- Starting from the best zero-shot prompt (.770), we varied the three things the tutorial lists: demonstrations (number, order, choice), the decoder (label scoring, temperature, majority vote over samples) and chain of thought. Nothing beat the baseline; each change either moved the model's label preferences or added noise.
- Demonstrations hurt, and more of them hurt more: .750 / .713 / .707 with 3 / 6 / 9 demonstrations (1 / 2 / 3 per label). The reason is a label shift: "Maybe" falls from 38% of answers to 12%, the lost neutrals become "No" (contradiction answers 34% → 52%), and neutral F1 drops from .69 to .44 while entailment F1 rises slightly (.80 → .84).
- Which demonstrations, and in which order, barely matters: three different random draws of demonstrations land within 1.3 points of each other (.742–.755 with 3 demos), and grouped / interleaved / shuffled order give .708 / .713 / .723, all within the ±.02 spread.
- Decoding changes noise, not preferences. Scoring the three label words directly (a constrained decoder) gives the same answer as greedy generation on 98% of items (.767 vs .770). Sampling lowers accuracy as temperature rises (.760 / .716 / .673 at 0.3 / 0.7 / 1.0) while the answer shares stay the same; majority vote over 5 samples recovers most of the loss (.749).
- Chain of thought hurts (.672, or .643 with a 5-sample vote) and is another label shift, toward "Maybe" (58% of answers; entailment F1 .80 → .50). In 94% of outputs the model states its answer before any reasoning, so the "reasoning" is an explanation of a choice already made, not a route to it.

**On slide (short)**

- No extra beat zero-shot (.770); each shifted labels or added noise
- More demonstrations, lower accuracy: "Maybe" falls from 38% to 12% of answers
- Demo choice and order: within 1.3 and 1.5 points, inside the noise
- Decoding: label scoring = greedy (98% same); sampling adds noise only
- Chain of thought: answer first (94%), then explanation; "Maybe" 58%

**Table: what we changed, on the best zero-shot prompt (accuracy mean ± std; share of answers Yes / Maybe / No)**

| Change | Qwen accuracy | Qwen answers Y / M / N | Llama accuracy |
|---|---|---|---|
| none (zero-shot, greedy) | .770 ± .003 | 28 / 38 / 34% | [ ] |
| 3 demonstrations | .750 ± .016 | 35 / 20 / 45% | [ ] |
| 6 demonstrations | .713 ± .022 | 36 / 13 / 52% | [ ] |
| 9 demonstrations | .707 ± .013 | 36 / 12 / 52% | [ ] |
| 6 demos: grouped / shuffled | .708 / .723 | 36 / 11 / 52% | [ ] |
| label scoring (constrained) | .767 ± .006 | 27 / 40 / 33% | [ ] |
| sampling, T = 0.3 / 0.7 / 1.0 | .760 / .716 / .673 | 27 / 42 / 31% | [ ] |
| majority of 5 samples (T = 0.7) | .749 ± .011 | 28 / 39 / 33% | [ ] |
| chain of thought | .672 ± .018 | 12 / 58 / 30% | [ ] |

*Caption:* Demonstrations push answers away from "Maybe", chain of thought toward it; sampling lowers accuracy without moving the shares.

**Example (right column): chain of thought answers first, then explains**

```
User:   Premise: A guy riding a BMX bicycle along a trail.
        Hypothesis: A guy riding a BMX bicycle outside.

Qwen:   Answer: Maybe
        Explanation: The premise states "...along a trail," which
        indicates that the person is outdoors ... the premise
        specifies an outdoor setting while the hypothesis does not.
        Therefore ... we cannot definitively say that the hypothesis
        is true.                         (gold: entailment ✗)
```

*Caption:* The explanation notices the scene is outdoors, then hedges anyway: reasoning written after the answer cannot change it.

**Sources** (recomputed 2026-12-04 from `records` in each `fold-*.json`)

- Runs: `prompting/predictions/snli/qwen-0.5b-instruct_yesno_expert_` + `k0_greedy_seed0`, `k0_score_seed0`, `k{1,2,3}-interleaved_greedy_seed{0,1,2}`, `k2-{grouped,shuffled}_greedy_seed{0,1,2}`, `k0_sample-t{0.3,0.7,1.0}-p1.0-n1_seed0`, `k0_sample-t0.7-p1.0-n5_seed0`, `k0_greedy_cot_seed0`, `k0_sample-t0.7-p1.0-n5_cot_seed0`.
- Demonstration rows pool 3 seeds × 5 folds = 15 runs (mean ± std over the 15); other rows are 5 folds. Answer shares and F1 are pooled over all items of the row.
- Per-seed means with 3 demos: .742 / .752 / .755.
- Sampling rows' answer shares: T = 0.3 28/39/33%, T = 0.7 27/41/32%, T = 1.0 27/42/31% (table shows T = 1.0). Grouped row shares shown; shuffled 36/14/50%.
- Score vs greedy: same predicted label on 2,935 of 3,000 items (97.8%).
- Chain of thought: 94% of the 3,000 outputs start with "Answer:"; median length 60 words. With 5-sample vote: .643 ± .015, answers 13 / 51 / 37%.
- Example: `k0_greedy_cot_seed0/fold-0.json`, first gold-entailment item predicted Maybe; output abridged with "...".
- Llama: [ ] (stage 1).

**Oral prep** (background for the day; not on the slide)

*What a demonstration is.* A worked example placed in the prompt before the real question: a premise, a hypothesis and the correct answer, written as an earlier user turn and model reply. "k" in the code is demonstrations per label, so k = 1 / 2 / 3 means 3 / 6 / 9 demonstrations, always balanced across labels. They are drawn from a pool that never overlaps the test items; the seed decides which ones.

*Order conditions.* Grouped = all entailment demos, then all neutral, then all contradiction (E E N N C C). Interleaved = E N C E N C. Shuffled = random. Both grouped and interleaved always end on a contradiction demo; the shuffled draws for fold 0 happened to end on a neutral one. Small models are known to lean toward the label of the last demonstration (recency bias; Zhao et al., 2021, "Calibrate Before Use"; citation from memory, verify). Shuffled scoring highest (.723) and keeping slightly more "Maybe" (14%) fits that, but the differences are within the noise, so on the slide we call order a tie.

*Why demonstrations hurt here (interpretation, speculative).* SNLI neutrals are the hardest label for humans and models. Seeing worked examples seems to make the model commit: it says "Yes" a bit more accurately (entailment F1 up) but stops hedging, so neutrals turn into "No". A 0.5B model copies surface patterns of the demonstrations more than it learns the decision rule from them.

*Decoders tried* (tutorial slides 9–10). Greedy: take the most likely token. Sampling: draw the next token at random from the model's distribution; temperature T < 1 sharpens it towards greedy, T > 1 flattens it. Label scoring is a constrained decoder: instead of letting the model write anything, compare the probability it gives to "Yes", "Maybe" and "No" and take the largest; it cannot produce an unparseable answer and gives a probability per label (which we will reuse for abstention on slide 5). Majority vote over 5 samples is a consensus decoder ("self-consistency").

*Why sampling only adds noise.* The answer shares stay at about 28 / 40 / 32% at every temperature, so the model's preferences do not change; on items where it is unsure, a random draw sometimes picks the less likely label. Majority voting cancels much of that randomness, which is why it recovers to .749, but it cannot beat greedy, which already takes the most likely answer.

*Why chain of thought fails at 0.5B.* The CoT instruction asks for reasoning then a final "Answer: X" line, but 94% of outputs start with the answer. The explanation that follows is a justification, and it often argues against itself (example on slide). This matches Wei et al. (2022, `papers/13_wei2022_chain-of-thought.pdf`, p. 4): chain of thought "does not positively impact performance for small models", gains appear only at "∼100B parameters", and "models of smaller scale produced fluent but illogical chains of thought".

*Uncertainty.* Demonstration rows have 15 runs (3 demo draws × 5 samples), so their std includes which demonstrations were chosen; that is why it is larger (±.013–.022) than the zero-shot ±.003. Differences under about 2 points between rows are treated as ties.

**Likely follow-ups**

- *Did you try many-shot or demonstrations chosen by similarity?* No; with accuracy falling at every step from 3 to 9, more random demonstrations were unlikely to help. Similarity-based selection is a reasonable next step.
- *Is the constrained decoder pointless then?* For accuracy, yes (98% same answers). Its value is the per-label probability, which makes abstention possible (slide 5).
- *Why not force reasoning before the answer?* We could reorder the output format ("Reasoning: … Answer: …"), but a 0.5B model's explanations already contradict themselves; we did not expect a gain worth the 60× longer outputs.

## Slide 3: Fine-tuning [ ]% of the weights with LoRA lifts accuracy from .770 to [ ]

**Bullets**

- LoRA freezes every pretrained weight matrix W and learns a small correction next to it, ΔW = B·A, where A and B are thin matrices of rank r (we try r = 4, 16, 64). Only A and B are trained: [ ] parameters for Qwen at r = 16, [ ]% of the model. Gradients and optimiser state exist only for those, which is what makes fine-tuning fit on one GPU slice.
- We fine-tune on the exact question the prompted model was asked (Yes / No / Maybe, expert instruction), on class-balanced SNLI train pairs that never include the 3,000 evaluation pairs, with the loss on the answer word only. Scored on the same 5 samples × 600 as slides 1–2, with the constrained decoder (compare the probabilities of Yes / Maybe / No).
- Result: [ ] with 10k training pairs at r = 16, against .770 for the best prompt; [ ] for Llama-1B. [ ] (which labels improved; whether the "Maybe" problem is gone).
- More data matters more than rank: [ ] (accuracy across 1k / 10k / 50k pairs vs across r = 4 / 16 / 64). Training cost grows with pairs, not with rank: [ ] minutes and [ ] GB at 50k pairs.
- Trade-off we settled on: [ ] (config), because [ ]. Held-out loss tracks training loss [ ] (no / some overfitting at 1 epoch).

**On slide (short)**

- LoRA trains a rank-r correction B·A beside each frozen weight: [ ]% of weights
- Same question as the prompt; answer-only loss; never trains on the test pairs
- [ ] → [ ] accuracy (Qwen), [ ] (Llama); [ ]
- Data beats rank: [ ]
- Chosen: [ ], because [ ]

**Table: accuracy on the 5 samples (Qwen, LoRA on all linear layers, mean ± std over 2 seeds × 5 samples)**

| Rank r | 1k pairs | 10k pairs | 50k pairs |
|---|---|---|---|
| 4 | [ ] | [ ] | [ ] |
| 16 | [ ] | [ ] | [ ] |
| 64 | [ ] | [ ] | [ ] |

*Caption:* [ ]

**Table: what each choice costs (one A100)**

| System | Trained params | Peak GPU memory | Train time | Accuracy |
|---|---|---|---|---|
| Qwen, prompt | 0 | [ ] | 0 | .770 |
| Qwen r16, attention | [ ] | [ ] | [ ] | [ ] |
| Qwen r16, all layers | [ ] | [ ] | [ ] | [ ] |
| Llama, chosen LoRA | [ ] | [ ] | [ ] | [ ] |

*Caption:* [ ]

**Sources**

- LoRA runs: `prompting/lora/<run>/meta.json` (params, memory, time), `log_history.json` (losses); predictions `prompting/predictions/snli/<model>-lora-<run>_yesno_expert_k0_score_seed0/`.
- All [ ] (stages 2–4).

**Oral prep** (background for the day; not on the slide)

*What LoRA does* (Hu et al., 2022, `papers/14_hu2022_lora.pdf`). A layer computes h = W x. Full fine-tuning learns a new W (d × k numbers). LoRA keeps W frozen and adds h = W x + (α/r) · B A x, with A of size r × k and B of size d × r. B starts at zero, so training starts exactly from the pretrained model. The paper's motivation: the change a task needs has a low "intrinsic rank", so a rank-r update captures most of it. After training, B A can be added into W ("merged"), so inference costs the same as the base model; we do this when evaluating.

*Why it makes fine-tuning affordable.* Training memory = weights + gradients + optimiser state + activations. Adam keeps two extra numbers per trained parameter, so full fine-tuning needs roughly 4× the weights in memory (plus activations); with LoRA, gradients and Adam state exist only for A and B (about 1–2% of the weights), so memory is close to the frozen weights plus activations. The paper reports 10,000× fewer trainable parameters and 3× less GPU memory for GPT-3 175B. Each adapter is a few MB, so every sweep configuration can be kept.

*Counting LoRA parameters.* For a module mapping k inputs to d outputs, LoRA adds r · (k + d). Qwen2.5-0.5B (24 layers, width 896, MLP width 4,864, grouped-query attention with key/value width 128): per layer at r = 16, attention q, k, v, o add 16 · (1,792 + 1,024 + 1,024 + 1,792) = 90,112 and the MLP gate, up, down add 3 · 16 · 5,760 = 276,480. Over 24 layers: 2.2M (attention only, ~0.4% of 494M) or 8.8M (all linear, ~1.8%). Hand calculation; confirm against meta.json.

*Why answer-only loss.* Our prompt is ~100 tokens of which the answer is 1 word plus an end-of-turn token. The course script trained on the whole conversation, so most of the gradient went into reproducing the fixed instruction. Masking the prompt (label −100) puts all the training signal on the decision.

*Why train on the same prompt.* So the only thing that differs from slide 1's best result is the weights: same question, same decoder, same evaluation items.

*Hyperparameters and why.* Rank r: capacity of the update (4 → 64 = 16× more trainable parameters). Training pairs: how much task signal. Target modules: attention only (what the LoRA paper mostly used) vs attention + MLP. Fixed: learning rate 2e-4 (the course default, common for LoRA), 1 epoch, batch 32, alpha = 2r (so the update's scale does not change with r), dropout 0.05.

*Overfitting check* (tutorial slide 18: "keep overfitting in mind … checking if training and heldout loss/performance diverge"). 600 held-out train pairs give a loss curve alongside the training loss.

*Leakage control.* Training pairs exclude every evaluation pair and exact duplicates. SNLI reuses premises, so a training pair can share a premise with an evaluation pair (different hypothesis); this is the standard SNLI train/test situation too.

**Likely follow-ups**

- *Why not full fine-tuning?* [ ] (memory estimate vs LoRA from meta.json); LoRA paper shows parity on many tasks.
- *Why 1 epoch?* SNLI is large; with 10k–50k pairs one pass is [ ] (check loss curves).
- *Does the fine-tuned model still need the instruction?* Not tested; it was trained with it, so we keep it for a like-for-like comparison.

## Slide 4: Does it hold up under domain shift and paraphrase?

[ ]

## Slide 5: Does it hold up under the tautology test, and can abstaining avoid errors?

[ ]

## Slide 6: Is it worth it compared with P1 and P2?

[ ]
