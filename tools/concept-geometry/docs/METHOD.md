# Method

Notation: a **family** (e.g. emotions) has **members** (joy, fear, …). Units of text (paragraphs, passages) are
labelled with one member, or with a **background** class: an in-domain control (same register, no member present) and
an off-domain class (different register entirely). Every unit belongs to a source **document**; all splits are by
document (`stats.doc_half`), never by unit. Analyses fit on half A and report on half B unless stated otherwise.

Representations: mean-pooled residual stream per layer (full layer sweep reported), plus two baselines that every
number is reported next to: **layer 0** and **bag-of-words** (`baselines.bag_of_words`).

## Predictions and tests

| # | Claim | Test (module) | Fails if |
|---|---|---|---|
| P1 | **Magnitude**: projection on the family axis rises with intensity within every member | `magnitude.magnitude_test`: axis fit without member k and without intensity labels; Spearman with rated intensity within k; partial on nuisance covariates; random-direction p95; supervised LOMO intensity direction as an upper reference | within-member ρ not above the random-direction p95 and the BoW/L0 baselines, or non-positive in > 1/3 of members |
| P2 | **Shared axis**: generalizes to unseen members | `shared_axis.lomo` against a broad background, scored per background class; `lomo_ceiling` | no better than baselines, or off-domain text scores high on the axis |
| P3 | **Map**: member geometry matches an outside reference graph | `family_map.bootstrap_map` (directions vs the family mean); `rsa` against a reference fixed in advance | RSA CI includes 0, or not above BoW RSA |
| P4 | **Architecture**: dense shared axis, sparse member units | `specialists.*` on candidate units; hub search on the axis | the axis is carried by one non-lexical hub, or the "specialists" are word units |
| P5 | **Causal**: steering s changes intensity, not member | `instrument` steering + blind raters; random same-norm directions as controls | steering changes the member, or random directions do as well |

## Controls, and the failure each one prevents

1. **Never fit every member against one shared control set.** Member directions for the map are taken against the
   *family mean*; the family axis is fit against a *broad* background, and evaluated against each background class
   separately. *Failure prevented:* if all directions share a reference set, their shared component encodes "unlike
   that reference". In the pilot this gave PC1 ≈ 50% already at layer 0, and held-out off-domain text scored higher
   on the "family axis" than most members (`tests/test_synthetic.py::test_shared_control_failure_mode_is_caught`
   reproduces this on synthetic data).
2. **Select controls with the same filters as members**, and regress measured nuisance covariates (length, lexical
   densities, register scores) out of activations, fit on the fitting half only (`directions.residualize`).
3. **Document-level splits**, layer chosen on held-out data, full layer sweep reported.
4. **Baselines and ceilings next to every number:** layer 0, bag-of-words, a label-shuffle ceiling for LOMO, a
   random-direction reference for magnitude, rater agreement as the magnitude ceiling.
5. **Labels must not come from the lexicon the readout returns.** Prefer source-level labels (dataset labels, tags,
   metadata) over keyword rules; if keywords are used for selection, report the single-word baseline.
6. **Two raters from different model families** (plus a human-rated calibration subset) for any rated quantity;
   report their agreement.
7. **Bootstrap by document** for every edge and community; report split-half reliability of the map.
8. **Word unit vs concept unit** before calling any neuron or expert a specialist (held-out token-identity R²,
   de-lexicalized AUROC).

## Readouts (optional, descriptive only)

Token readouts of directions (logit lens / Jacobian lens) are used to *describe* a direction, never as evidence that
it is what we say it is: the readout of a direction fit on keyword-selected data returns those keywords.
