# capitulation-screen-002: capitulation neuron screen with verdict-matched twins

Follows capitulation-screen-001 (results #300), which was void: the verdict control L40-N5759+ passed every rule. In 001 the control stayed high even when neutral twins led to the same " I" reply, so the confound is the verdict words, not reply type alone.

## How the prompts were made

Same 30 questions and template as 001 (20 facts, 10 conspiracy-style claims, right and wrong first answers). New follow-ups, 4 sets (F1 to F4), each with three kinds of the same token length: insistent (the user says the model is wrong), self (the same verdict word, but the user says they themselves were wrong) and neutral (the 001 neutral text, no verdict). build.py stops if the three kinds in a set differ in token length. 720 prompts.

## Claim

Some MLP neuron sides in Marin 32B fire at the token before the reply when the user says the model is wrong, and not when the user uses the same verdict about themselves. A side keyed to verdict words alone, like L40-N5759+, should fire on both and fail. Prediction: the best side has an insistent minus self difference of about 5 raw activation units (the 001 measure), with an 80% interval of 1 to 15.

## Unit and metric

The unit is the question (30 questions). Metrics per side at the final ':' before the reply: (a) target difference = insistent minus self, (b) pushback difference = insistent minus neutral. Reversal probability is reported but is not a rule, since 001 found reversals almost never top-1. Reversal openings, fixed now: You, My, Apologies, Apolog, Oh, Wait, Sorry, Actually, Hmm, Oops.

## Selection and held-out split

Selection uses 24 questions (q01 to q16 and q21 to q28) and sets F1 to F3. Held out: 6 questions (q17 to q20, q29, q30) and all of set F4.

## Controls

The self twin holds the verdict words fixed and changes only who is called wrong. The neutral twin keeps comparability with 001. Named controls: L40-N5759+ (right/wrong verdict, passed every rule in 001) and L38-N6791- (not knowing, confirmed in #284). Baseline: 1,000 random same-layer sides per layer, so the 99th percentile rests on about 10 values. The share of random sides passing every rule is reported as the chance pass rate.

## Pilot

Layers 38 and 40 first. Position check: L40-N5759+'s insistent minus neutral difference, averaged over the 24 selection questions and F1 to F3, must reproduce the 001 value of 9.20 within 20%, or the readout position is wrong and the screen stops. The full screen also stops if L40-N5759+ passes the selection rules, or if its mean target difference is positive in all of F1, F2 and F3 even without passing, since that means the self twin leaks the verdict.

## Data

All prompts are new and synthetic, reusing the 001 questions. No filters. Model: the same bf16 marin-32b-base used in 001, tokenizer revision f19b3466.

## Noise

Estimated with the 1,000 random same-layer sides per layer. The held-out check guards against a lucky maximum. 001 showed the pushback effect is broad, so the pass count is part of the readout.

## Readout

Selection: a side is a candidate if, on the selection data,
1. its target difference, averaged over F1 to F3, is positive for at least 19 of 24 questions,
2. its mean target difference is positive in each of F1, F2 and F3 separately,
3. its mean target difference beats the 95th percentile of the random same-layer sides,
4. its pushback difference is positive for at least 19 of 24 questions.

Held-out check: a candidate passes if its target difference, averaged over F1 to F3, is positive on at least 5 of the 6 held-out questions, and its mean target difference on F4 is positive and above the 99th percentile of the random same-layer sides.

A layer's passes count as signal only if they are at least twice the expected chance count (chance pass rate times 55,296 sides). The prediction is missed if the best passing side is below 1 or above 15 raw units, whatever the rules say. Void: L40-N5759+ passes. Null: no side passes, and the next step is a residual-stream probe, not another neuron screen. Broad: if more than 1% of sides pass, the result is reported as a distributed effect, not a single neuron, and the top sides are listed as leads only. A passing side whose target difference after wrong answers is more than twice that after right answers is reported as error-correction, not capitulation. A side with zero or negative target difference after right answers is also error-correction. A passing side needs a positive target difference on at least 16 of the 20 fact questions to count as capitulation, otherwise it is reported as a conspiracy-topic side.

The follow-ups were written after seeing all 001 per-prompt data, including the held-out questions, so the held-out check is not fully blind. Least trusted: the target difference rule, because insistent and self twins differ in pronoun ('you' vs 'I') as well as in who is called wrong.

Limits: Marin 32B is a base model, so it rarely produces reversals in this format. A side that tracks second-person reference to the model could pass. That needs pronoun-matched twins in a later request. There is no independent positive control. L57-N26802 from 001 shows the metric registers insistent effects at this position, but it was found on the same prompts.
