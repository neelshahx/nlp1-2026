# Project 3: LLMs for SNLI (script)

Deck is generated from this file; edit here, never in Keynote. Missing values are `[ ]` (render as TBD). Ledger: `project3-ledger.md`.

Audience: course examiners and TAs; they know NLI, SNLI, the tutorial and our P1/P2 decks.
Each slide's **Tag:** (2 words, bottom left) names the part of the assignment it answers.
Budget: at most 5 bullets and 2 tables/figures (or an example prompt/response) per slide.

Title slide: **LLMs for SNLI** · Project 3 · Dario, Emil, Neel · NLP1 2026 · Code: https://github.com/neelshahx/nlp1-2026/tree/main/prompting

## Slide 1: Prompt wording mostly shifts which label the LLM prefers

**Tag:** LLM prompting

**Bullets**

- We prompt frozen, instruction-tuned LLMs zero-shot with the Top token (greedy) decoder, no training: Qwen2.5-0.5B-Instruct (the tutorial's model) and Llama-3.2-1B-Instruct (a second family of similar size). Each prompt is scored on 5 disjoint, class-balanced samples of 600 SNLI pairs; the spread across samples is our uncertainty.
- For Qwen, asking for an everyday answer word (Yes / No / Maybe) beats asking for a letter (A / B / C) on all 15 sample × instruction comparisons, by 4 points with the minimal instruction and by 19–20 with the other two.
- Letters fail through a label preference, not through misunderstanding: with the minimal instruction the model answers C (contradiction, the last option) 52% of the time against 33% true, and 568 of 1,000 neutrals become C.
- Spelling out label definitions pushes the preference further: C rises to 63% of answers and entailment recall falls from 67% to 18%, while entailment precision stays at 95%. The model got more cautious about "entailment", not better at NLI.
- The best prompt wins the same way: the "expert" instruction (premise = a photo caption) makes the model say "Yes" more, raising entailment recall from 47% to 74% at similar precision (93% → 88%), for .770 overall. The next question is whether demonstrations, sampling or chain of thought move it beyond label preference.
- Llama-3.2-1B shows the same effect, only stronger: it gives one Label to most Pairs ("No" for 99% with the minimal or definitions instruction; "A" for 84% with minimal letters), so the wording mostly chooses which Label. Its best prompt is the same as Qwen's, at .480, still with 74% "No".

**On slide (short)**

- Frozen LLMs Qwen2.5-0.5B and Llama-3.2-1B, zero-shot, Top token (greedy); 5 samples × 600 balanced SNLI pairs
- Qwen: Yes / No / Maybe beats A / B / C in all 15 comparisons, by 4 to 20 points
- Letters over-use the last option, C (contradiction): 52% of answers (33% true)
- Label definitions push C to 63%: entailment recall 67% → 18%
- Framing the premise as a photo caption (Expert), as SNLI's annotators saw it, raises entailment recall 47% → 74%: best at .770
- Llama-1B mostly gives the same answer to everything ("No" for 99% with two instructions); with the best prompting strategy (same as Qwen's) it reaches .480, still 74% "No"

**Table: accuracy by framing and instruction (0-shot, greedy; mean ± std over 5 samples)**

| Instruction | Qwen A/B/C | Qwen Yes/No/Maybe | Llama A/B/C | Llama Yes/No/Maybe |
|---|---|---|---|---|
| Minimal (task only) | .667 ± .016 | .710 ± .015 | .310 ± .012 | .339 ± .003 |
| Definitions | .479 ± .002 | .666 ± .021 | .350 ± .011 | .342 ± .004 |
| Expert (photo caption) | .571 ± .016 | .770 ± .003 | .404 ± .021 | .480 ± .016 |

*Caption:* For Qwen, Yes / No / Maybe scores higher than A / B / C with every instruction; Llama-1B gives one Label to most Pairs, and the wording mainly changes which one.

**Example (right column): the best prompt and a response**

```
Model: You are an expert annotator for natural language inference.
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
- Llama (jobs 30187081–86, 2026-12-04): `prompting/predictions/snli/llama-1b-instruct_{mc,yesno}_{minimal,defined,expert}_k0_greedy_seed0/fold-{0..4}.json`. Confusion counts over 5 folds (rows gold E/N/C, columns predicted E/N/C/unparseable):
  - letters, minimal: E 865/6/45/84 · N 856/2/51/91 · C 814/6/62/118 → A for 84% of answers
  - letters, definitions: E 350/650/0/0 · N 302/698/0/0 · C 333/663/1/3 → B for 67%
  - letters, expert: E 433/0/566/1 · N 338/2/652/8 · C 202/0/776/22 → C for 66%
  - words, minimal: E 9/4/987/0 · N 2/10/988/0 · C 0/1/999/0 → No for 99%
  - words, definitions: E 26/0/974/0 · N 10/0/990/0 · C 1/0/999/0 → No for 99%
  - words, expert: E 347/74/579/0 · N 115/163/722/0 · C 5/65/930/0 → No for 74%
- Llama best Prompt with the Top Label decoder (job 30187052): .529 ± .007, answers 18 / 20 / 62% (Y / M / N).
- Llama fp32 reruns (jobs 30206379–80, 2026-12-05): `llama-1b-instruct-fp32_yesno_expert_k0_{greedy,score}_seed0/`: Top token .480 ± .015, Top Label .520 ± .003. Decoders disagree on 370 / 3,000 Pairs (No → Maybe 238, No → Yes 103, Yes → Maybe 29); Top Label right on 201, Top token on 81; top-2 renormalised probability gap median 7e-5, max 1.1e-4. So bf16 rounding was not the cause: the model is itself indifferent between "No" and another Label on these Pairs.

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

*Why letters lose.* The confusion counts show letters over-predict C, the last option. Two explanations fit and our data cannot separate them: position bias (small models favour the last listed option) and weak "symbol binding" (mapping a meaning onto an arbitrary letter and back; Robinson, Rytting & Wingate, 2023, ICLR, "Leveraging Large Language Models for Multiple Choice Question Answering", `papers/16_robinson2023_mc-symbol-binding.pdf`, p. 1: "This ability varies greatly by model"; on p. 5 GPT-2 and other weaker models are near chance). Words avoid both: the answer is the meaning, in phrasing the model has seen often. A control that would separate them: reorder the options (C = entailment) and see whether the bias follows the letter or the label.

*Why definitions hurt.* With definitions, true entailments mostly become B (641 of 1,000) and true neutrals mostly become C (721), so everything shifts one step toward C. Plausible reading (speculative): "must also be true" sets a bar of certainty that few SNLI entailments meet for a 0.5B model, so it hedges. Precision for A stays high (.95): when it does say A it is right; it just says it rarely.

*Why expert wins.* With words, the minimal instruction sends half the true entailments to "Maybe" (520 of 1,000). The expert instruction, which tells the model the premise is a photo caption (how SNLI was annotated), cuts that to 243, so entailment recall rises .47 → .74. Again a change in label preference, now in the helpful direction.

*Unparseable answers.* Only letters + minimal had any: 29 of 3,000 ("A (A)" ×21, "A," ×5, "A, B" ×2, "A (B)" ×1), counted as wrong. Most are clearly "A": the parser was strict, not the model confused. Counting them all as correct would add at most about 1 point (.667 → ~.677); no conclusion changes.

*Selection caveat.* The best prompt was picked on these same 3,000 items, so .770 is slightly optimistic. The untouched test sets on slides 4–6 (snli-dev, MNLI) give the fair comparison. SNLI is public, so pretraining contamination cannot be ruled out.

**Likely follow-ups**

- *Why such small models?* Each prompt configuration is 3,000 generations and we ran ~28; the assignment also asks to keep a similar size when switching family.
- *Is the framing gain real?* Words win on every one of the 15 paired comparisons; the smallest gap is +1.7 points.
- *Is .770 good?* Similar to our P2 single models in CV (GRU .759), but on different items; the fair comparison is on the shared test sets (slide 6).
- *Why not tune the parser?* It affects ≤ 1% of answers and ≤ 1 point; we report it rather than hide it.

## Slide 2: No prompting strategy beat zero-shot for Qwen; Llama gained by evening out its labels

**Tag:** LLM prompting

**Bullets**

- Starting from the best zero-shot prompt (.770 Qwen, .480 Llama), we varied the three things the tutorial lists: demonstrations (number, order, choice), the decoder (Top Label, temperature, majority vote over samples) and chain of thought. For Qwen nothing beat the baseline; for Llama, demonstrations and the Top Label decoder did. In both models the changes mostly moved the Response shares.
- Demonstrations hurt, and more of them hurt more: .750 / .713 / .707 with 3 / 6 / 9 demonstrations (1 / 2 / 3 per label). The reason is a label shift: "Maybe" falls from 38% of answers to 12%, the lost neutrals become "No" (contradiction answers 34% → 52%), and neutral F1 drops from .69 to .44 while entailment F1 rises slightly (.80 → .84). Llama goes the other way, .480 → .548 / .588 / .573: demonstrations show each answer equally often, and its "No" share falls from 74% to 20–33%. The same shift is a loss for a model that was close to balanced and a gain for one that said "No" to almost everything.
- Which demonstrations, and in which order, barely matters: three different random draws of demonstrations land within 1.3 points of each other (.742–.755 with 3 demos), and grouped / interleaved / shuffled order give .708 / .713 / .723, all within the ±.02 spread. Llama's .603 / .588 / .594 is also a tie.
- Decoding changes noise, not preferences. Top Label (pick the most probable of the three Label words) gives the same answer as Top token (greedy: the single most probable next token) on 98% of items (.767 vs .770). Sampling lowers accuracy as temperature rises (.760 / .716 / .673 at 0.3 / 0.7 / 1.0) while the Response shares stay the same; majority vote over 5 samples recovers most of the loss (.749). For Llama Top Label scores higher (.480 → .529; .520 in fp32), but this is tie-breaking, not a better decision: on the 370 Pairs where the two decoders disagree (fp32), "No" and the chosen Label differ in probability by less than 0.0001, and the lowercase spellings' tiny mass tips them away from "No" ("No" share 74% → 62%). Sampling hurts it too (.445 / .402 / .384; vote .434).
- Chain of thought hurts (.672, or .643 with a 5-sample vote) and is another label shift, toward "Maybe" (58% of answers; entailment F1 .80 → .50). In 94% of outputs the model states its answer before any reasoning, so the "reasoning" is an explanation of a choice already made, not a route to it. Llama does reason first (median 119 words), but scores .368: 17% of its outputs never give a final answer in the requested form.

**On slide (short)**

- Few-shot, decoders and chain of thought mostly changed which labels the model used: worse for Qwen (near-even), better for Llama (74% "No")
- Demonstrations: Qwen "Maybe" 38% → 12% (worse); Llama "No" 74% → 33% (better)
- Demo choice (3 random draws) and order (grouped / interleaved / shuffled): inside the noise for both models
- Top Label (constrained decoder) matches Top token for Qwen; Llama's +5 points come from near-ties it would abstain on with a 0.8 confidence threshold; sampling just adds noise
- Chain of thought hurts both: Qwen answers before reasoning; Llama reasons, but 17% never give the final "Answer: X" line

**Table: what we changed, on the best zero-shot prompt (accuracy mean ± std; Response shares Yes / Maybe / No)**

| Change | Qwen accuracy | Qwen Y / M / N | Llama accuracy | Llama Y / M / N |
|---|---|---|---|---|
| none (zero-shot, Top token) | .770 ± .003 | 28 / 38 / 34% | .480 ± .016 | 16 / 10 / 74% |
| 3 demonstrations | .750 ± .016 | 35 / 20 / 45% | .548 ± .040 | 31 / 49 / 20% |
| 6 demonstrations | .713 ± .022 | 36 / 13 / 52% | .588 ± .018 | 57 / 9 / 33% |
| 9 demonstrations | .707 ± .013 | 36 / 12 / 52% | .573 ± .036 | 63 / 5 / 32% |
| 6 demos: grouped / shuffled | .708 / .723 | 36 / 11 / 52% | .603 / .594 | 44 / 17 / 39% |
| Top Label decoder | .767 ± .006 | 27 / 40 / 33% | .529 ± .007 | 18 / 20 / 62% |
| sampling, τ = 0.3 / 0.7 / 1.0 | .760 / .716 / .673 | 27 / 42 / 31% | .445 / .402 / .384 | 25 / 34 / 41% |
| consensus: majority of 5, τ = 0.7 | .749 ± .011 | 28 / 39 / 33% | .434 ± .012 | 21 / 29 / 51% |
| chain of thought | .672 ± .018 | 12 / 58 / 30% | .368 ± .014 | 30 / 32 / 21% |

*Caption:* Demonstrations move Qwen away from "Maybe" (worse) and Llama away from "No" (better); sampling lowers accuracy in both. τ = sampling temperature. Llama's chain-of-thought shares leave out 17% unparseable answers.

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
- Demonstration rows pool 3 seeds × 5 folds = 15 runs (mean ± std over the 15); other rows are 5 folds. Response shares and F1 are pooled over all items of the row.
- Per-seed means with 3 demos: .742 / .752 / .755.
- Sampling rows' Response shares: τ = 0.3 28/39/33%, τ = 0.7 27/41/32%, τ = 1.0 27/42/31% (table shows τ = 1.0). Grouped row shares shown; shuffled 36/14/50%.
- Score vs greedy: same predicted label on 2,935 of 3,000 items (97.8%).
- Chain of thought: 94% of the 3,000 outputs start with "Answer:"; median length 60 words. With 5-sample vote: .643 ± .015, answers 13 / 51 / 37%.
- Example: `k0_greedy_cot_seed0/fold-0.json`, first gold-entailment item predicted Maybe; output abridged with "...".
- Llama (jobs 30187052, 30187366–87, 2026-12-04): same run names with `llama-1b-instruct_` in place of `qwen-0.5b-instruct_`. Demonstration rows pool 3 seeds × 5 folds; grouped row shares shown (shuffled 46 / 6 / 48%); sampling shares are τ = 1.0 (τ = 0.3 17 / 28 / 54%, τ = 0.7 22 / 33 / 45%).
- Llama chain of thought: 0% of outputs start with "Answer:"; median 119 words; 517 of 3,000 (17.2%) unparseable, typically ending "Therefore, the hypothesis is probably true." With 5-sample vote: .473 ± .018, answers 38 / 41 / 21%.

**Oral prep** (background for the day; not on the slide)

*What a demonstration is.* A worked example placed in the prompt before the real question: a premise, a hypothesis and the correct answer, written as an earlier user turn and model reply. "k" in the code is demonstrations per label, so k = 1 / 2 / 3 means 3 / 6 / 9 demonstrations, always balanced across labels. They are drawn from a pool that never overlaps the test items; the seed decides which ones.

*Order conditions.* Grouped = all entailment demos, then all neutral, then all contradiction (E E N N C C). Interleaved = E N C E N C. Shuffled = random. Both grouped and interleaved always end on a contradiction demo; the shuffled draws for fold 0 happened to end on a neutral one. Language models lean toward the label of the last demonstrations (recency bias; Zhao et al., 2021, ICML, "Calibrate Before Use", `papers/17_zhao2021_calibrate-before-use.pdf`, p. 4: "the tendency to repeat answers that appear towards the end of the prompt"; shown for GPT-3 at 2.7B–175B, not for models as small as ours). Shuffled scoring highest (.723) and keeping slightly more "Maybe" (14%) fits that, but the differences are within the noise, so on the slide we call order a tie.

*Why demonstrations hurt here (interpretation, speculative).* SNLI neutrals are the hardest label for humans and models. Seeing worked examples seems to make the model commit: it says "Yes" a bit more accurately (entailment F1 up) but stops hedging, so neutrals turn into "No". A 0.5B model copies surface patterns of the demonstrations more than it learns the decision rule from them.

*Decoders tried* (tutorial slides 9–10). Top token (greedy): take the most likely next token over the whole vocabulary and parse the first word. Sampling: draw the next token at random from the model's distribution; temperature τ < 1 sharpens it towards greedy, τ > 1 flattens it. Top Label: instead of letting the model write anything, add up the first-token probability of each Label's spellings ("Yes"/"yes", …) and take the largest of the three; it cannot produce an unparseable answer and gives a probability per label (which we will reuse for abstention on slide 5). Majority vote over 5 samples is a consensus decoder.

*Why sampling only adds noise.* The Response shares stay at about 28 / 40 / 32% at every temperature, so the model's preferences do not change; on items where it is unsure, a random draw sometimes picks the less likely label. Majority voting cancels much of that randomness, which is why it recovers to .749, but it cannot beat greedy, which already takes the most likely answer.

*Why chain of thought fails at 0.5B.* The CoT instruction asks for reasoning then a final "Answer: X" line, but 94% of outputs start with the answer. The explanation that follows is a justification, and it often argues against itself (example on slide). This matches Wei et al. (2022, `papers/13_wei2022_chain-of-thought.pdf`, p. 4): chain of thought "does not positively impact performance for small models", gains appear only at "∼100B parameters", and "models of smaller scale produced fluent but illogical chains of thought".

*Why the same change helps Llama and hurts Qwen.* Accuracy depends on two things: how well the model separates the Labels, and how often it uses each one. Our Samples are exactly one third per Label, so a model whose Response shares are far from one third loses accuracy for that reason alone. Qwen's zero-shot shares (28 / 38 / 34%) are already close to one third, so anything that moves them costs accuracy. Llama's (16 / 10 / 74%) are far off, so anything that pulls them toward balance gains, even without better reasoning. Demonstrations are balanced across Labels, so they pull toward one third; that is our explanation for the opposite signs (an interpretation, not tested directly).

*Why Top Label helps Llama but not Qwen.* We first suspected bf16 rounding (logits near 27 are spaced 0.125 apart, so ties are common, and Top token breaks a tie by lowest token id, which is "No"). Rerunning in fp32 rules that out: Top token is still .480 and Top Label .520. On every Pair where they disagree, "No" and the other Label are within 0.0001 in probability, so the extra lowercase spellings ("maybe", "yes") decide. The model has no real preference on those Pairs; Top Label happens to break the tie towards the rarer Labels, which pays on a balanced Sample.

*Llama's unparseable chain of thought.* The parser looks for the final "Answer: X" line the instruction asks for. 17% of Llama's outputs end in prose instead ("Therefore, the hypothesis is Maybe."). A lenient parser would recover some, but at most .368 + .172 = .540 even if every one of them were right, which is still about the zero-shot Top Label decoder. We kept one parser for every run.

*Uncertainty.* Demonstration rows have 15 runs (3 demo draws × 5 samples), so their std includes which demonstrations were chosen; that is why it is larger (±.013–.022) than the zero-shot ±.003. Differences under about 2 points between rows are treated as ties.

**Likely follow-ups**

- *Did you try many-shot or demonstrations chosen by similarity?* No; with accuracy falling at every step from 3 to 9, more random demonstrations were unlikely to help. Similarity-based selection is a reasonable next step.
- *Is Top Label pointless then?* For accuracy, yes (98% same answers). Its value is the per-label probability, which makes abstention possible (slide 5).
- *Why not force reasoning before the answer?* We could reorder the output format ("Reasoning: … Answer: …"), but a 0.5B model's explanations already contradict themselves; we did not expect a gain worth the 60× longer outputs.

## Slide 3: LoRA lifts accuracy from .770 to .871; more data helps, more rank does not

**Tag:** LoRA fine-tuning

**Bullets**

- LoRA freezes every pretrained weight matrix W and learns a small correction next to it, ΔW = B·A, where A and B are thin matrices of rank r (we try r = 4, 16, 64). Only A and B are trained: 8.8M parameters for Qwen at r = 16, 1.8% of the model. Gradients and optimiser state exist only for those, which is what makes fine-tuning fit on one GPU slice.
- We fine-tune on the exact question the prompted model was asked (Yes / No / Maybe, expert instruction), on class-balanced SNLI train pairs that never include the 3,000 evaluation pairs, with the loss on the answer word only. Scored on the same 5 samples × 600 as slides 1–2, with the Top Label decoder (compare the probabilities of Yes / Maybe / No).
- Result: .871 ± .018 with 50k training pairs at r = 16 (.855 with 10k), against .770 for the best prompt; Llama-1B reaches .888 ± .014 (from .480 prompted). The Label preference is gone: Response shares are 35 / 34 / 32%, and neutral F1 rises from .69 to .81 (10k anchor). Generating the answer instead of scoring the three words gives .871 with no unparseable answers and the same Label on 99.1% of Pairs, so Top Label hides nothing.
- More data matters more than rank: going from 1k to 50k pairs adds 4–6 points, while going from r = 4 to 64 changes accuracy by at most 0.5 points at 10k and 50k pairs; with 3 seeds, the posterior puts 84–99% of the difference inside ±1 point (ROPE, Bayesian correlated t-test as in P1–P2), against 15% for 10k vs 50k pairs (+1.5 points, 85% that 50k is better). Training time grows with pairs (0.3 / 1.4 / 6.6 minutes), not with rank; peak memory is 19–24 GB at every rank, because it is set by batch size × vocabulary, not by the adapter. Attention-only adapters (2.2M parameters) reach .865 against .871 for all layers, a practical tie (82% inside ±1 point).
- Trade-off we settled on: r = 16 on all linear layers with 50k pairs (6.6 minutes, 14 SBU), because data is where the gains are and rank costs nothing in time or memory; r = 4 would do almost as well with a quarter of the parameters. Held-out loss keeps falling with training loss (0.27 → 0.18 over 313 steps at 10k), so 1 epoch does not overfit. One failure: r = 64 with 1k pairs collapsed on one seed (never answers "Maybe", .39); its held-out loss flagged it (.57 vs .26).

**On slide (short)**

- LoRA trains a rank-r correction B·A beside each frozen weight: 1.8% of weights
- Trained on slide 1's best prompting strategy with loss only on the answer word, so only the weights differ; no test pair is ever seen in training
- .770 → .871 (Qwen), .480 → .888 (Llama); Response shares back to 35 / 34 / 32%
- Data beats rank: 1k → 50k pairs +4–6 points; r 4 → 64 inside ±1 point (84–99%)
- Chosen: r = 16, all layers, 50k pairs; cost grows with data, not rank

**Table: accuracy on the 5 samples (Qwen, LoRA on all linear layers, mean ± std over seeds × 5 samples; 3 seeds at 10k and 50k, 2 at 1k)**

| Qwen, rank r | 1k pairs | 10k pairs | 50k pairs |
|---|---|---|---|
| 4 | .809 ± .013 | .854 ± .015 | .865 ± .015 |
| 16 | .826 ± .016 | .855 ± .014 | .871 ± .018 |
| 64 | .591 ± .213 | .851 ± .018 | .869 ± .019 |

*Caption:* 1k → 50k pairs adds 4–6 points; rank 4 → 64 adds nothing. Rank 64 with 1k pairs collapsed on one of two seeds.

**Table: what each choice costs (one A100)**

| Model (50k pairs) | Trained params | Peak GPU memory | Train time | Accuracy |
|---|---|---|---|---|
| Qwen, prompt | 0 | — | 0 | .770 |
| Qwen r4, all layers | 2.2M (0.4%) | 23.5 GB | 6.7 min | .865 |
| Qwen r16, attention | 2.2M (0.4%) | 20.5 GB | 5.2 min | .865 |
| Qwen r16, all layers | 8.8M (1.8%) | 23.6 GB | 6.6 min | .871 |
| Qwen r64, all layers | 35.2M (7.1%) | 24.1 GB | 6.7 min | .869 |
| Llama r16, all layers | 11.3M (0.9%) | 28.8 GB | 9.9 min | .888 |

*Caption:* Quadrupling the trained parameters changes neither time nor memory; both are set by the data and batch, not the adapter.

**Sources**

- LoRA runs: `prompting/lora/<run>/meta.json` (params, memory, time), `log_history.json` (losses); predictions `prompting/predictions/snli/<model>-lora-<run>_yesno_expert_k0_score_seed0/`.
- Anchor (job 30187598, 3:01 elapsed): `lora/qwen-0.5b-instruct_r16_a32_all_n10000_lr0.0002_e1.0_seed0/meta.json`: 8,798,208 trainable of 502,830,976 incl. LoRA (1.78% of the 494M base); 9,999 pairs, 1.15M tokens, 313 steps, 83.9 s, peak 20.93 GB; per Sample .875 / .833 / .848 / .860 / .860. Confusion over 5 folds (rows gold E/N/C): E 891/92/17 · N 122/809/69 · C 26/108/866; F1 E .874, N .805, C .887.
- Loss (`log_history.json`): held out .270 (step 50) → .214 → .187 → .193 → .182 → .179 → .177 (313); training ≈ .19 at the end.
- Sweep (jobs 30188560–84, 17 runs; attention 30190022–26; greedy check 30190027): `python -m dario.lora_results` prints the grid and cost table from `prompting/lora/*/meta.json` and the predictions. Accuracy is mean ± std over seeds × 5 Samples; memory and time are means over seeds. Seed 2 (jobs 30206516–23, 2026-12-05) for r4 / r16 / r64 at 10k and 50k and attention at 10k and 50k. ROPE table (`rope_table`, compared on the seeds both have): r4 vs r16 1k −1.8 pt (.00 / .15 / .85; 2 seeds); r64 vs r16 1k −23.6 (.04 / .01 / .94); r4 vs r16 10k −0.1 (.00 / .99 / .01); r64 vs r16 10k −0.4 (.01 / .84 / .15); r4 vs r16 50k −0.5 (.00 / .86 / .14); r64 vs r16 50k −0.2 (.01 / .92 / .06); attention vs all 50k −0.6 (.00 / .82 / .18); 50k vs 10k +1.5 (.85 / .15 / .00); shares are P(A better) / P(inside ±1 pt) / P(B better). Percentages of trained parameters are of the 494M base.
- r = 64, 1k, seed 1: training loss 2.04 → .59, held-out .568; answers 58% Yes, 42% No, 0% Maybe; per-Sample .36–.41. Seed 0: held-out .262, .79.
- Greedy check: `qwen-0.5b-instruct-lora-r16_a32_all_n50000_lr0.0002_e1.0_seed0_yesno_expert_k0_greedy_seed0`, .871, 0 unparseable, outputs "Yes" 1,072 / "No" 988 / "Maybe" 940; 99.1% same Label as Top Label.
- Llama (jobs 30190540–41): `lora/llama-1b-instruct_r16_a32_all_n50000_lr0.0002_e1.0_seed{0,1}/meta.json`, 11.27M trainable (0.90% of 1.24B), 28.8 GB peak, 9.9 min train; .888 ± .014 over 2 seeds × 5 Samples.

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

- *Why not full fine-tuning?* For a 0.5B model it would probably fit: Adam with fp32 master weights needs about 16 bytes per parameter, ~8 GB for 494M, on top of the ~20 GB of activations we already use. LoRA's memory saving is therefore small here (activations dominate); its real gains are small adapters (35 MB file at r = 16, stored in fp32, vs ~1 GB for a full bf16 copy) and no risk of drifting far from the pretrained model. At 7B+ the optimiser state would not fit on one slice, which is where LoRA becomes necessary. (Estimate, not measured.)
- *Why 1 epoch?* Held-out loss is still falling slowly at the end of one pass, so a second epoch might add a little; but 1k → 50k pairs added more than any other knob, and new pairs are free in SNLI, so more data beats more passes.
- *Does the fine-tuned model still need the instruction?* Not tested; it was trained with it, so we keep it for a like-for-like comparison.

## Slide 4: LoRA withstands new genres far better than P2's best model, but rule-built Pairs still break it

**Tag:** Robustness testing

**Bullets**

- Domain shift: MNLI fiction and telephone (every Pair of each genre in MNLI dev-matched: 1,973 and 1,966). MNLI reused SNLI's collection protocol (crowdworkers write an entailed, a neutral and a contradicting hypothesis for each premise), so the change is the genre of the premises: written narrative and transcribed speech instead of photo captions. No model here was trained on MNLI. Reference: all 9,838 Pairs of SNLI dev.
- LoRA holds up: Qwen LoRA −.089 / −.099 and Llama LoRA −.097 / −.116 (fiction / telephone), against −.237 / −.254 for the P2 ensemble. The paired difference in drops is +.14 to +.16 for both adapters on both genres (Qwen LoRA vs P2 ensemble: +.148 [.124, .173] fiction, +.156 [.132, .181] telephone), entirely outside the ±1 pt ROPE. On MNLI the LoRA models are 23–24 points more accurate than the P2 ensemble.
- Why, in SNLI's own terms: on the 3,107 SNLI dev Pairs that P2's hypothesis-only model gets wrong (where the hypothesis alone does not give the Label away), LoRA keeps .77–.81 while P2 falls to .52–.55. LoRA loses 16–18 points from easy to hard Pairs, P2 38–39. P2 leans on hypothesis shortcuts, which do not travel to new genres; LoRA much less so.
- Construction shift: SICK (600 balanced Pairs from its test split) keeps caption-like sentences but builds hypotheses by rule-based rewrites. Here the advantage disappears: Qwen LoRA −.204, Llama LoRA −.179, prompted Qwen −.179, P2 ensemble −.215; LoRA vs P2 ensemble gap +.011 [−.025, .046] (Qwen) and +.036 [−.000, .072] (Llama). Both lose SICK neutrals (LoRA neutral recall .36–.37, ~48% called contradiction; P2 .30); P2 also calls 34% of contradictions entailment, LoRA 4%.
- Fine-tuning helps beyond pretraining on fiction: prompted Qwen (Top Label) drops −.154 / −.105, so LoRA's drop is smaller by +.065 [.044, .087] on fiction, but on telephone the two tie (+.007 [−.015, .026]).
- Paraphrase: a T5 paraphraser rewrites only the hypothesis (median 30% of words changed, 6.7% unchanged). Neel hand-checked 50: 43 keep the Label (86%, 95% interval 74–93%); the 7 others changed the meaning (e.g. "The child is secretly a 50 year old man" → "A 50-year-old man is keeping a secret from the child"). Every model loses 8–11 points; LoRA (−.075 / −.078) only 1 point less than the P2 ensemble (−.089; gap +.011 to +.014), which ~14% Label noise could explain. LoRA gives the same answer on Paraphrase and original most often (86–88% vs 81% for the P2 ensemble, 78% for the prompt).

**On slide (short)**

- MNLI: SNLI's protocol, new genres. SICK (Marelli et al., 2014): photo and video captions rewritten by rules (negation, opposites, active ↔ passive, word swaps)
- MNLI: LoRA drops 9–12 points; P2 ensemble 24–25 (paired gap 14–16 points)
- Hard Pairs (hypothesis alone misleads): LoRA .77–.81, P2 .52–.55
- SICK: everyone drops 18–22; about half of SICK neutrals become contradiction
- Paraphrased hypotheses (43 of 50 keep the label when checked by hand): every model drops 8–11 points, so ~14% label noise limits this test

**Table: accuracy on each Test set (drop from snli-dev)**

| Model | snli-dev | MNLI fiction | MNLI telephone | SICK | Paraphrase |
|---|---|---|---|---|---|
| Qwen prompt | .806 | .650 (−.156) | .698 (−.107) | .627 (−.179) | .703 (−.103) |
| Qwen LoRA | .895 | .806 (−.089) | .796 (−.099) | .691 (−.204) | .817 (−.078) |
| Llama LoRA | .915 | .818 (−.097) | .799 (−.116) | .736 (−.179) | .840 (−.075) |
| P2 GloVe GRU | .784 | .520 (−.265) | .504 (−.281) | .576 (−.209) | .679 (−.105) |
| P2 GloVe max-pool | .776 | .525 (−.250) | .498 (−.278) | .572 (−.204) | .686 (−.089) |
| P2 ensemble | .811 | .575 (−.237) | .557 (−.254) | .597 (−.215) | .722 (−.089) |

*Caption:* 95% intervals: ±.01 on snli-dev and Paraphrase (9.8k Pairs), ±.02 on MNLI (2k), ±.04 on SICK (600). LoRA drops 9–12 points on MNLI where P2 drops 24–28; on SICK everyone drops 18–22.

**Table: accuracy on easy vs hard SNLI dev Pairs (hard = P2's hypothesis-only model is wrong)**

| Model | Easy (6,731) | Hard (3,107) | Gap |
|---|---|---|---|
| Qwen prompt | .852 | .706 | .146 |
| Qwen LoRA | .951 | .772 | .180 |
| Llama LoRA | .965 | .807 | .157 |
| P2 GloVe GRU | .905 | .523 | .382 |
| P2 ensemble | .934 | .547 | .387 |

*Caption:* Where the hypothesis alone points to the wrong Label, P2 drops to near .5 and LoRA stays near .8. Gap intervals are ±.02.

**Sources**

- SICK construction (Marelli et al., 2014, LREC, `papers/18_marelli2014_sick.pdf`, §3 and Tables 3, 5): 1,500 sentence pairs from the 8K ImageFlickr captions and the SemEval 2012 MSR video descriptions, normalised, then expanded by rules: meaning-preserving (active ↔ passive, near synonyms, added modifiers, …) for similar meaning; negation, opposite determiners (a → no) and semantic opposites for contradiction; word scrambling (swapping a verb's arguments) for same words, different meaning. Every normalised sentence is paired with all expansions (12% of pairs are unrelated); labels come from crowdworkers (CrowdFlower).
- `PYTHONPATH=. uv run python results/slides/testsets_summary.py --full --compare "Qwen LoRA" "P2 ensemble" --compare "Llama LoRA" "P2 ensemble" --compare "Qwen prompt, Top Label" "Qwen LoRA"` prints the accuracy table, intervals (bootstrap over Pairs, 2,000 resamples), paired drop comparisons and consistency. SICK has no full version, so `--full` uses its 600 Pairs, with drops from snli-dev-full.
- Test sets (jobs 30206497–523 and rebuild 30207012–22, 2026-12-05): `dario/robustness_sets/{snli-dev,mnli-fiction,mnli-telephone,snli-paraphrase}-full.csv` (9,838 / 1,973 / 1,966 / 9,834 Pairs; the Paraphrase set drops 4 Pairs whose Paraphrases collide with another Pair) and `sick.csv` (600). LLM predictions `dario/predictions/<testset>/<run>/`; P2 `results/<eid>/final/predictions/seed-<s>-<testset>.csv`.
- LoRA rows: r16 all layers, 50k Pairs, 2 seeds (2 replicates). Prompt: yesno + expert, Top token (greedy), 1 replicate. P2: final refits, 2 seeds each; P2 ensemble = mean Label probability over the 3 models × 2 seeds (as in P2; .811 on SNLI dev, as in P2).
- Intervals: Qwen LoRA snli-dev .895 [.889, .900], fiction .806 [.791, .822], telephone .796 [.780, .812], SICK .691 [.657, .725], Paraphrase .817 [.809, .824]; Llama LoRA .915 [.910, .920], .818 [.804, .834], .799 [.783, .815], .736 [.702, .768], .840 [.834, .847]; P2 ensemble .811 [.804, .819], .575 [.553, .598], .557 [.536, .578], .597 [.558, .635], .722 [.714, .731].
- Paired drop gaps vs P2 ensemble (ROPE shares LoRA more robust / equivalent / less): Qwen LoRA fiction +.148 [.124, .173] (1.00 / 0 / 0), telephone +.156 [.132, .181] (1.00), SICK +.011 [−.025, .046] (.53 / .35 / .12), Paraphrase +.011 [−.000, .022] (.56 / .44 / 0); Llama LoRA fiction +.140 [.115, .164], telephone +.138 [.114, .164], SICK +.036 [−.000, .072] (.93 / .07 / .01), Paraphrase +.014 [.003, .026] (.76 / .24 / 0). Qwen LoRA vs Qwen prompt (Top Label): fiction +.065 [.044, .087], telephone +.007 [−.015, .026] (ROPE .39 / .55 / .07), SICK +.022 [−.016, .057], Paraphrase +.029 [.018, .040].
- Not on the slide: Llama prompted (.485 on snli-dev; it mostly answers "No", so its small drops mean little); P2 BERT matching (.756; −.200 / −.233 / −.128 SICK / −.080 Paraphrase).
- Hand check: `dario/robustness_sets/snli-paraphrase-handcheck.csv` (verdict column, Neel, 2026-12-05) on the 600-Pair Paraphrase set (same paraphraser and settings as the full set): 43 ok, 7 changed, 0 bad; Wilson 95% interval .738–.930. Changed: snli-dev-2361, 4689, 339, 355, 5768, 9748, 8632. Words changed (bag-of-words, hypothesis, 600 set): mean .335, median .300, unchanged 6.7%. Paraphraser `humarin/chatgpt_paraphraser_on_T5_base`, 5 beams, best beam that differs from the input.
- Consistency (same prediction on Paraphrase and original, `rb.consistency`, matched within replicate, full set): Qwen prompt 78.2% (Top Label 78.1%), Qwen LoRA 86.2%, Llama LoRA 87.8%, P2 ensemble 80.9%, GRU 75.5%, max-pool 77.6%, BERT 76.5%, Llama prompt 81.6%.
- Hard Pairs: `PYTHONPATH=. uv run python results/slides/p3_shortcuts.py --full`. Hypothesis-only model = P2's GloVe LSTM with `combiner=hypothesis_only` (`results/snli-glove-bowman-lstm-combiner=hypothesis_only-865f2705`), mean probability over its fold models, on all SNLI dev: 3,109 hard ids, 3,107 of them in snli-dev-full. Gap intervals (bootstrap over Pairs): Qwen prompt .146 [.128, .165], Qwen LoRA .180 [.166, .194], Llama LoRA .157 [.143, .171], P2 GRU .382 [.365, .398], P2 ensemble .387 [.368, .405].
- BDA: `PYTHONPATH=. uv run python results/slides/p3_shortcuts.py --full --bda` (output kept in the ledger, 2026-12-05); models Qwen prompt, Qwen LoRA, Llama LoRA, P2 GRU, P2 ensemble; LoRA replicates = 2 seeds.
- 600-Pair versions (earlier draft of this slide): Qwen LoRA −.049 / −.098, Llama LoRA −.073 / −.108, P2 ensemble −.227 / −.255; same conclusions.

**Oral prep** (background for the day; not on the slide)

*What MNLI is.* MultiNLI (Williams et al., 2018) was collected with SNLI's protocol and the same three Labels, but premises come from ten genres of written and spoken English, not photo captions; so SNLI → MNLI isolates a genre change (plus different crowdworkers and years). Dev-matched holds the five training genres, including fiction and telephone; that name refers to MNLI's own training data, which none of our models saw. We picked fiction (long literary sentences) and telephone (disfluent conversation: "uh", "you know") as two different ways to be far from captions.

*Why LoRA transfers better than P2.* P2 models learned SNLI from scratch on top of GloVe or a small BERT; they pick up caption-specific shortcuts (word overlap, negation words in the hypothesis) that do not carry over. The LLM brings broad pretraining on many genres, and LoRA only adjusts it slightly (1.8% of weights), so most of that general knowledge stays. Prompted Qwen also has the pretraining but is weaker to start with, and its Label preference shifts on new text.

*Why paraphrases.* A model that understands the sentence should give the same Label to a rewording. We paraphrase the hypothesis only, so the premise and gold Label stay fixed and any change in the prediction comes from wording. T5 is a different model family from Qwen/Llama, so it is not just rewording in the tested model's own style.

*Why a hand check, and what it means.* An automatic paraphraser can change the meaning; then the gold Label is wrong and a "drop" is not the model's fault. 7 of 50 changed meaning (a passive that swapped roles, "playing" → "listening", "shots" → "pictures", "on duty" → "engaged in combat"). With 50 items the true rate is somewhere around 7–26%, so drops of 5–12 points cannot be separated from label noise.

*Hard Pairs* (Gururangan et al., 2018, `papers/10`; same idea as P2's analysis). Train a model that sees only the hypothesis; where it is right, the hypothesis alone gives the Label away (e.g. "nobody", "sleeping" → contradiction; "tall", "sad" → neutral). Pairs it gets wrong are "hard": solving them needs the premise. A model that relies on such cues loses most on the hard Pairs. Caveat: the hypothesis-only model is a P2-style GloVe model trained on the same SNLI train, so P2's errors are partly correlated with it by construction; that inflates P2's gap somewhat. Even so, P2 at .52–.55 on hard Pairs is far below LoRA's .77–.81, and the 600-Pair and full versions agree. Fine-tuning raises the gap slightly over the prompt (.146 → .157–.180), so LoRA does pick up some SNLI cues, but far fewer than P2.

*Bayesian data analysis, as in P2* (`p3_shortcuts.py --full --bda`; P2's `nli.analysis.fit_bda`). Model: correctness of each prediction ~ model intercept + per-model weights on gold Label, hypothesis and premise length, word overlap, negation, and SNLI cue words pointing to the gold Label (`cue_gold`) or to another Label (`cue_misleading`); cue words come from SNLI train (top 15 per Label). A positive weight means the model is more often right when the feature is high. We compare weights between models (posterior of the difference, logit scale, standardised features).
- On P2's 898 SNLI dev analysis items: no weight differs clearly between LoRA and P2 (every 95% interval crosses 0). Too few items, and in domain the cues are mostly right.
- On MNLI (1,973 / 1,966 Pairs), the pattern is the hard-Pairs result again. Llama LoRA − P2 ensemble: `cue_gold` −.30 [−.45, −.14] fiction, −.20 [−.35, −.07] telephone; negation −.31 [−.44, −.16], −.28 [−.41, −.14]; `cue_misleading` +.23 [.09, .36] fiction, +.12 [−.01, .24] telephone. In words: SNLI cue words and negation help P2 more when they point the right way, and hurt it more when they mislead. LoRA's correctness depends less on them. Qwen LoRA vs P2 GRU: same signs (negation −.16 / −.26, `cue_gold` −.14 / −.13).
- LoRA vs prompted Qwen: LoRA's `cue_gold` weight is higher (+.44 [.09, .83] SNLI dev, +.18 [.05, .32] fiction), so fine-tuning does pick up some SNLI cues (also seen as a slightly larger hard-Pairs gap), but far less than P2 relies on them.
- Diagnostics: max r_hat ≤ 1.005, 0 divergences on all three fits (2 chains).

*Why full Test sets.* The first version used 600 balanced Pairs per Test set (±.03–.04 intervals). We rescored on every Pair of SNLI dev and of each MNLI genre (±.01–.02); conclusions are the same, intervals are tighter, and the full sets keep SNLI's and MNLI's natural Label mix (close to balanced anyway).

*How to read the paired comparison.* For each bootstrap resample of Pairs, we compute both models' drops on the same Pairs and take the difference; the interval is the 2.5–97.5 percentiles. Pairing removes the noise of which Pairs happened to be sampled.

**Likely follow-ups**

- *Is MNLI really out of domain for an LLM?* Not for pretraining: MNLI text is public and may be in Qwen's or Llama's pretraining data, and the genres are ordinary English. It is out of domain for our fine-tuning (SNLI only), which is what the drop measures.
- *Why is telephone harder than fiction for LoRA?* Speech transcripts break sentence structure; we did not analyse this further. P2 drops about the same on both.
- *Why add SICK?* MNLI keeps SNLI's protocol and changes the genre. SICK (Marelli et al., 2014) keeps caption-like sentences but builds hypotheses by systematic rewrites (negation, role swaps, active ↔ passive) instead of crowdworker writing. SNLI's protocol leaves shortcuts such as negation words signalling contradiction (Gururangan et al., 2018, `papers/10`), so SICK tests whether a model learned NLI or SNLI's way of building Pairs. Caveats: SICK's Label guidelines differ slightly; read from a CSV mirror (`yangwang825/sick`, counts match the official 4,906-Pair test split). Results (600 balanced Pairs; drops from all of SNLI dev): SICK is the hardest shift for LoRA: Qwen LoRA .691 (−.204), Llama LoRA .736 (−.179), as large as prompted Qwen's −.179 (.627). The loss is almost all neutrals: LoRA's neutral recall falls .82–.85 → .36–.37 and about 48% of SICK neutrals are called contradiction (entailment and contradiction recall stay .80–.94). Likely cause: many SICK neutrals pair unrelated sentences, which SNLI's same-photo convention teaches to call contradiction (speculative, not checked item by item). P2 on SICK (job 30206266): ensemble .597 (−.215), GRU .576 (−.209), max-pool .572 (−.204), BERT .627 (−.128). Paired drop gaps: Qwen LoRA vs P2 ensemble +.011 [−.025, .046] (ROPE shares .53 / .35 / .12), Llama LoRA vs P2 ensemble +.036 [−.000, .072] (.93 / .07 / .01), Qwen LoRA vs Qwen prompt (Top Label) +.022 [−.016, .057]. Confusion (rows gold E/N/C → share predicted E/N/C): Llama LoRA N .16/.36/.48, C .04/.05/.91; P2 ensemble N .26/.30/.44, C .34/.08/.58. So both stumble on neutrals; P2 additionally calls high-overlap contradictions (SICK's "not" / antonym rewrites) entailment, LoRA does not.
- *Why not a better paraphraser?* An LLM paraphraser (e.g. DIPPER, `papers/15`) would likely change fewer meanings but costs GPU time and may share the tested model's biases; for 600 hypotheses the hand check is the cheaper quality control.

## Slide 5: LoRA ignores the tautology; a selective decoder keeps it above .93 on new genres

**Tag:** Robustness testing

**Bullets**

- Tautology test (Naik et al., 2018, "word overlap" stress test): append "and true is true" to every hypothesis of SNLI dev. Logically the Label cannot change, so any drop is a model reacting to irrelevant words. It targets the known SNLI shortcut that extra words not in the premise mean "neutral".
- LoRA ignores it: −.004 (Qwen) and −.005 (Llama), with Response shares unchanged. Prompted Qwen falls −.227 (Top Label; −.194 Top token) and the P2 ensemble −.110; both move toward neutral (Maybe share 39% → 71% for the prompt, 31% → 56% for the P2 ensemble). Paired gap LoRA vs P2 ensemble +.105 [.094, .117] for both adapters.
- Mitigation without new training data: a selective decoder that abstains. Using the Top Label probabilities (renormalised over the three Labels), answer only when the top Label is at least 0.8, and pass the rest to a person.
- Confidence stays informative under genre shift: at 0.8, Qwen LoRA answers 80% of snli-dev at .959, and on MNLI it answers only 51–52% but those answers are .93–.94 correct. Falling Coverage is itself a warning that the input is unusual. SICK is the exception: LoRA still answers 69–75% but only .76–.79 of those are right; 70–79% of its confident errors are SICK neutrals called contradiction. Abstention catches unfamiliar text, not a systematic misreading.
- The same 0.8 makes the P2 ensemble answer only 8–9% of MNLI (averaging six models flattens its probabilities), and prompted Qwen only 21% of Tautology Pairs. The threshold has to be chosen per model on the Samples, never on the Test sets.

**On slide (short)**

- Tautology: append "and true is true"; the Label cannot change
- LoRA drops 0.5 points; prompted Qwen 23 and P2 ensemble 11, both pushed to neutral
- Mitigation: a selective decoder that abstains when the top Label probability is below 0.8
- MNLI: LoRA answers half, .93–.95 correct; Coverage drop flags unusual input
- SICK: LoRA answers 69–75% at only .76–.79: confident neutral → contradiction errors

**Table: Tautology test, accuracy (drop) and share of neutral answers (all 9,838 SNLI dev Pairs)**

| Model | snli-dev | Tautology | Neutral share |
|---|---|---|---|
| Qwen prompt (Top Label) | .803 | .576 (−.227) | 39% → 71% |
| Qwen LoRA | .895 | .890 (−.004) | 33% → 34% |
| Llama LoRA | .915 | .910 (−.005) | 32% → 33% |
| P2 ensemble | .811 | .701 (−.110) | 31% → 56% |

*Caption:* "and true is true" changes nothing logically; the prompt and P2 read it as new information.

**Figure: accuracy on answered Pairs as the confidence threshold rises (dots: 0.8)**

![coverage](figures/p3_coverage.png)

*Caption:* Raising the threshold buys accuracy on SNLI dev and MNLI; on SICK, LoRA's most confident answers are its least accurate. Dots: threshold 0.8.

**Sources**

- Figure: `PYTHONPATH=. uv run python results/slides/p3_figures.py --only coverage` (thresholds 0.34–0.99, curves cut below 5% Coverage, MNLI = fiction and telephone pooled). Values at 0.8, Coverage / accuracy on answered Pairs:

| Model | snli-dev | MNLI fiction | MNLI telephone | SICK | Tautology |
|---|---|---|---|---|---|
| Qwen prompt (Top Label) | 51% / .909 | 44% / .787 | 45% / .851 | 46% / .815 | 21% / .776 |
| Qwen LoRA | 80% / .959 | 52% / .938 | 51% / .932 | 69% / .758 | 67% / .963 |
| Llama LoRA | 83% / .966 | 54% / .950 | 51% / .931 | 75% / .793 | 71% / .974 |
| P2 ensemble | 47% / .955 | 9% / .878 | 8% / .838 | 30% / .765 | 28% / .925 |

- Tautology numbers: same command as slide 4 (`testsets_summary.py --full`); `dario/robustness_sets/snli-tautology-full.csv` built by `dario/perturbations.py` (`TAUTOLOGY = "and true is true"`, final punctuation kept at the end).
- Neutral shares (predictions, all replicates): Qwen prompt Top Label 3,877 → 6,970 of 9,838; Qwen LoRA 6,438 → 6,706 of 19,676; Llama LoRA 6,362 → 6,515 of 19,676; P2 ensemble 3,061 → 5,551 of 9,838. P2 single models: GRU .687 (−.098), max-pool .747 (−.029), BERT .499 (−.256).
- Paired gaps on Tautology: Qwen LoRA vs P2 ensemble +.105 [.094, .117]; Llama LoRA vs P2 ensemble +.105 [.094, .116]; Qwen LoRA vs Qwen prompt (Top Label) +.223 [.210, .235].
- Abstention: `rb.selective_summary(preds, 0.8)` on the `testsets_summary.collect` predictions (full sets + SICK); mean over replicates. At 0.9: Qwen LoRA 66% / .977 on snli-dev, 29–31% / .97 on MNLI, 52% / .798 on SICK; Llama LoRA 71% / .979, 28–33% / .97, 62% / .804 on SICK.
- Confident SICK errors (top Label ≥ 0.8, both seeds pooled): Qwen LoRA 201 of 831 answered, 140 gold neutral → contradiction; Llama LoRA 187 of 902, 148 neutral → contradiction; P2 ensemble 42 of 179, 35 neutral → contradiction.
- Threshold 0.8: from Abstention on the Samples (prompted Qwen Top Label: 49% Coverage / .888 at 0.8). Same value for every model here; not tuned per model.
- 600-Pair versions (earlier draft): tautology drops Qwen LoRA −.009, Llama LoRA −.008, prompt −.210, P2 ensemble −.092; abstention at 0.8 Qwen LoRA 79% / .952 snli-dev, 51–53% / .92–.95 MNLI.

**Oral prep** (background for the day; not on the slide)

*Why the Tautology test.* Naik et al. (2018) built "stress tests" for NLI; the word-overlap test appends "and true is true" because many SNLI models learned that low overlap between premise and hypothesis means neutral or contradiction. Adding words that are trivially true lowers overlap without changing meaning. We chose it over HANS because HANS has two Labels (entailment / non-entailment), which complicates comparison with our three-way models. (Paper not in `papers/`; cite from the course reading list.)

*Why prompted Qwen and P2 fail, and LoRA does not.* The prompt asks whether the hypothesis is true given the photo; "and true is true" is not in the photo, so a model reasoning on surface content answers "Maybe". P2 learned the same overlap shortcut from SNLI. LoRA was trained on 50k SNLI Pairs as well, so it is not obvious why it ignores the clause; likely the pretrained model recognises a tautology and LoRA leaves that intact. That is our interpretation, not tested.

*Why Abstention is a feasible mitigation.* It needs no new data: the Top Label decoder already gives three probabilities per Pair, and the rule is one comparison. It is expected to work if the model is less confident on Pairs it gets wrong, which is what we see: on every Test set the answered Pairs are more accurate than the full set. The cost is Coverage: someone has to handle the rest.

*Why renormalise.* The three Label tokens do not hold all the probability (a little goes to other tokens), so we divide by their sum to get a distribution over the three Labels before thresholding.

**Likely follow-ups**

- *Is LoRA overconfident?* On MNLI only slightly: at 0.8 it is .93–.95 right vs .96–.97 on snli-dev. On SICK, clearly: .76–.79 at the same threshold, because SICK's unrelated-sentence neutrals look like confident contradictions to a model trained on SNLI. A calibration plot per Test set would quantify this; a second check (disagreement between the two LoRA seeds) might catch some SICK errors, untested.
- *Why not just choose the threshold on each Test set?* That uses the Test set's Labels, which a deployed model would not have; the threshold must come from in-domain data.
- *Other mitigations?* Train on Pairs with the clause added (excluded by the task), or ensemble the two LoRA seeds and abstain when they disagree.

## Slide 6: Llama LoRA: .908 on SNLI test vs .814 for P2, and under half of P2's drop on new genres

**Tag:** Baseline comparison

**Bullets**

- Best model, chosen before testing (Llama LoRA: highest on the Samples and snli-dev), scored once on the 9,824 SNLI test Pairs: .908 [.903, .914] (seeds .906 / .910), against .814 for the P2 ensemble and .776 for the P1 BoW ensemble; paired gap to the P2 ensemble +.094 [.087, .101], entirely above the ±1 pt ROPE.
- The larger difference is robustness. On MNLI, LoRA drops 9–11 points on average where every P2 model drops 22–27; on the Tautology test LoRA drops under 1 point, the P2 ensemble 11. In absolute terms, Llama LoRA is .80–.82 on MNLI against .56–.58 for the P2 ensemble. The exception is SICK's rule-built Pairs, where LoRA drops about as much as P2 (−.18 to −.20 vs −.22).
- Training cost is not the problem, and neither is data: Qwen LoRA on 1k Pairs (.826 on the Samples) already beats a P2 GRU trained on 440k (.759 in CV). More data keeps helping but slowly: .871 at 50k, .884 at 137k, .893 on all 544k (74 GPU-minutes, the only run longer than a P2 GRU's 17–20 minutes). A 50k adapter trains in 7–10 GPU-minutes. The cost is elsewhere: every prediction runs a 0.5–1.2B-parameter model, and the pretraining (not ours) is many orders of magnitude larger than anything trained in P1–P2.
- Prompting alone is not worth it: prompted Qwen only ties the P2 ensemble on SNLI dev (.806 vs .811), drops 11–16 points on MNLI and 19 on the Tautology test; fine-tuning is what makes the LLM useful here.
- Uncertainty: full Test sets give ±.01–.02 intervals (SICK, 600 Pairs, ±.04); we compare models with a paired bootstrap on the same Pairs and a ±1 pt ROPE; adapters have only 2 seeds; SNLI and MNLI are public, so pretraining contamination cannot be ruled out.

**On slide (short)**

- We fixed Llama LoRA as our final model before touching SNLI test and scored it once: .908, against .814 for the P2 ensemble and .776 for P1
- Bigger win is robustness: MNLI drop 9–11 points vs 22–27; SICK equal
- LoRA on 1k Pairs beats P2 on 440k; every prediction runs a 0.5–1.2B model
- Prompting alone only ties P2 in domain and is fragile under shift

**Table: every model, accuracy and cost**

| Model | snli-dev | SNLI test | MNLI drop | Tautology drop | Params | Train time |
|---|---|---|---|---|---|---|
| P1 BoW MLP ensemble | — | .776 | — | — | 20.5M | not logged |
| P2 GloVe GRU | .784 | .785 | −.273 | −.098 | 11.2M | 18 min |
| P2 ensemble | .811 | .814 | −.245 | −.110 | 45.2M | 61 min |
| Qwen prompt | .806 | — | −.132 | −.194 | 0 | 0 |
| Qwen LoRA | .895 | — | −.094 | −.004 | 8.8M | 6.6 min |
| Llama LoRA | .915 | .908 | −.107 | −.005 | 11.3M | 9.9 min |

*Caption:* LoRA is best in domain and under genre shift. MNLI drop = mean of fiction and telephone; P2 ensemble = GRU + max-pool + BERT × 2 seeds.

**Figure: learning curve, accuracy by training Pairs**

![learning curve](figures/p3_learning_curve.png)

*Caption:* LoRA on 1k Pairs is above P2 on 440k: pretraining does most of the work. Bands ±1 std; held-out SNLI train Pairs, but not the same ones (CV folds vs Samples).

**Sources**

- Learning-curve figure: `PYTHONPATH=. uv run python results/slides/p3_figures.py --only learning`. Values:

| Model (Pairs: accuracy) | fewest | | | | all |
|---|---|---|---|---|---|
| Qwen LoRA r16 | 1k: .826 | 10k: .855 | 50k: .871 | 137k: .884 | 544k: .893 |
| P2 GloVe GRU | 44k: .624 | 110k: .706 | 220k: .732 | 440k: .759 | |

- snli-dev (all 9,838 Pairs), drops: slides 4–5 (`testsets_summary.py --full`); mean MNLI drop over fiction and telephone: Qwen prompt .132, Qwen LoRA .094, Llama LoRA .106, P2 GRU .273, max-pool .264, BERT .216, ensemble .245. P1 test .776: `results/slides/project1.pdf` (10 fold models ensembled). P2 test .785 / .814: `results/<GRU eid>/final/scores.csv`, `results/ens-gru+max+bert_match-94865d8c/final.csv`.
- P2 training time: sum of `secs` in `results/<eid>/final/history.csv` per seed: GRU 1,204 / 1,005 s, max-pool 589 / 621 s, BERT matching 105 / 117 s (total ~61 min for the ensemble's 6 models).
- LoRA training time and params: slide 3 (`meta.json`). Frozen base: 494M (Qwen), 1.24B (Llama).
- P1/P2 trained parameters (2026-12-05, counted by loading every saved `models/<id>/*.pt` on Snellius with `MODELS[kind].load()` and summing `numel`; all parameters trainable): P2 GloVe GRU 11,223,103 (embedding 37,704 × 300 = 11.0M, 98%); GloVe max-pool 11,162,503; BERT matching 238,103 (on top of a frozen bert-base, ~110M, used to precompute sentence vectors, not counted); P2 ensemble = 2 seeds × (11.22 + 11.16 + 0.24)M = 45.2M. P1 BoW MLP (`snli-bow-mlp-hidden_dim=128-n_blocks=0-f8c85fe5`): 2,048,515 per fold model (BPE bag of words, 8k vocab × 2 sentences → 128 → 3), 10 fold models = 20.5M. P1 training time was not logged (only `folds.csv`).
- Like for like on parameters: LoRA's 8.8–11.3M trained parameters sit on a frozen 0.5–1.2B model that runs at every prediction; P2's 11M are almost all a word-embedding table.
- SNLI test (ticket 13, choice recorded before the job): jobs 30206264–65, `dario/predictions/snli-test/llama-1b-instruct-lora-*`: seed 0 .9064, seed 1 .9099, mean .908; bootstrap over Pairs [.903, .914]. P2 ensemble recomputed on the same 9,824 Pairs: .8142 (matches P2's .814); members GRU .784 / .785, max-pool .775 / .778, BERT .765 / .756. Paired gap +.094 [.087, .101], 2,000 resamples, 100% of resamples above +1 pt.
- Learning curve (jobs 30205649–63, 2026-12-05): Qwen r16 all layers, 2 seeds, on the 5 Samples (mean ± std over 2 seeds × 5): 1k .826 ± .016, 10k .855 ± .014, 50k .871 ± .018 (3 seeds), 137k .884 ± .018, 544.2k .893 ± .018 (`python -m dario.lora_results`). On snli-dev (600 Pairs, seed 0 / 1): 1k .857 / .843, 10k .868 / .880, 50k .880 / .872, 137k .895 / .897, 544k .903 / .907. Cost: 137k 18.4 min, 25.0 GB, 39 SBU; 544k 73.7 min (17,007 steps, 62M tokens), 25.6 GB, 157 SBU; final held-out loss .116. 544.2k = all of SNLI train, class-balanced, minus the Samples. P2 GRU and max-pool learning curve: `results/snli-glove-bowman-{gru,max}-lc-train_fraction={0.1,0.25,0.5}-*/folds.csv` and the full runs, 5-fold CV × 2 seeds; train_fraction of each 4/5 training fold (~440k Pairs) = 44k / 110k / 220k / 440k. GRU .624 ± .021 / .706 ± .004 / .732 ± .006 / .759 ± .008; max-pool .605 / .702 / .724 / .753. Both evaluated on held-out SNLI train (CV folds for P2, the Samples for LoRA), not on the same Pairs.

**Oral prep** (background for the day; not on the slide)

*Why the choice was made beforehand.* Picking the model after seeing test scores would make the test score optimistic (it becomes another validation set). We wrote the choice and its reasons into ticket 13 before submitting the job.

*What an LLM achieves that P1–P2 did not.* Not mainly accuracy in domain (a few points): robustness to new genres and to an irrelevant clause, and useful confidence (slide 5). That is the case the tutorial asks for: the extra cost must buy something earlier approaches could not do.

*Resource view.* Training: LoRA is cheap because only 1–2% of weights are trained. Inference: P2's GRU has a few million parameters; Llama-1B runs 1.24B per Pair, so per-prediction compute is hundreds of times higher. Storage: an adapter is ~35–45 MB, but serving needs the base model too.

**Likely follow-ups**

- *Is the comparison fair to P2?* P2 used all ~550k training Pairs, our LoRA models 50k. The learning curve answers it: Qwen LoRA on all 544k reaches .893 on the Samples (.905 on snli-dev), +2 points over 50k, about Llama LoRA's level at 50k; and at 1k Pairs it is already above P2 at 440k. So LoRA's edge is not from data P2 lacked; P2 would need far more SNLI to catch up, if it could at all.
- *Would a larger P2 model close the robustness gap?* Not tested; P2's BERT (pretrained) dropped as much as the GloVe models, which suggests pretraining scale matters.
