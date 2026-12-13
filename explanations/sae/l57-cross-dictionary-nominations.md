# Cross-dictionary neuron nominations in Marin 32B layer 57

Task #65: Use SAEs to Find Neurons

## Summary

This analysis compares the released 32k and 64k TopK sparse autoencoders (SAEs) at layer 57. After masking two previously identified outlier neurons, the dictionaries nominated 7,458 common neurons using the maximum absolute encoder-decoder weight product. However, none of the shared candidates met the activation-validation rule in both dictionaries. A targeted follow-up on unused token positions increased firing coverage without recovering a passing candidate. The results suggest that weight-based agreement is useful for screening, but is not sufficient to establish a repeatable neuron-latent association.

## Checkpoints and data

Both dictionaries have 27,648 input dimensions, TopK = 32, and normalized decoder weights. The 32k dictionary uses per-neuron scale-normalized inputs; the 64k dictionary uses raw inputs. They are different training configurations, not a controlled width comparison.

- [SAE checkpoints](https://huggingface.co/alxcspr/stationhouse/tree/5b6a7495fbdb9923306bd4773cb17989bf11ecfe), revision `5b6a7495fbdb9923306bd4773cb17989bf11ecfe`: `sae-32k/layer=57/sae_L57_final/sae.safetensors` and `sae-64k/layer=57/sae_L57w64_final_s21000/sae.safetensors`.
- [Neuron atlas](https://huggingface.co/datasets/Station-house/marin-32b-neuron-atlas/tree/6402b9eb747e285b2809d0c51a1b1b8bc2da27a8), revision `6402b9eb747e285b2809d0c51a1b1b8bc2da27a8`: `pilot/fineweb-1m`, layer 57 `deep` vectors for `gate_pre` and `up`, token metadata and neuron scales.
- [SAE training code](https://github.com/alexcasper/marin-neuron-hunt/blob/sae/sae/train/train_sae.py) and [earlier layer-57 analysis](../../analyses/sae-L57/README.md).

## 1. Weight-based screening

For each latent j, two rules nominate a neuron i:

- Native agreement: the unique, nonzero maximum of the absolute encoder row and the unique, nonzero maximum of the absolute decoder row identify the same neuron.
- Joint product: the unique, nonzero maximum of `abs(E[j,i] * D[j,i])` identifies the neuron. This product is invariant under a positive reciprocal rescaling of encoder and decoder coordinates. It does not imply that independently trained latents represent the same feature.

All latents were screened, including those that may never fire on a given sample. The masked condition excludes N3872 and N13777 from nomination, following the earlier layer-57 investigation. This mask is not an intervention on the model or on SAE inputs.

| Rule | Mask | 32k nominated latents | 64k nominated latents | 32k distinct neurons | 64k distinct neurons | Shared neurons | Jaccard |
|---|---|---:|---:|---:|---:|---:|---:|
| Native | None | 4,455 | 23,133 | 1,187 | 12,033 | 853 | 0.0690 |
| Native | Outliers | 4,016 | 23,364 | 1,701 | 12,259 | 1,158 | 0.0905 |
| Joint | None | 32,341 | 63,070 | 7,989 | 20,902 | 6,511 | 0.2909 |
| Joint | Outliers | 32,165 | 63,062 | 9,187 | 21,009 | 7,458 | 0.3280 |

Native agreement after masking accounts for 12.26% of 32k latents and 35.65% of 64k latents. Before masking, N3872 alone accounts for 2,168 of 4,455 native nominations in the 32k dictionary and 553 of 23,133 in the 64k dictionary.

To account for the unequal number of latent rows, 32,768 rows were sampled without replacement from the 64k dictionary 200 times, including non-nominating rows (seed 65). Masked Jaccard medians were 0.1055 for native agreement and 0.3100 for the joint product. The corresponding empirical 2.5th to 97.5th percentiles were [0.1024, 0.1083] and [0.3061, 0.3142]. These are subsampling ranges, not confidence intervals. Equal-size subsampling does not control for training differences or latent firing rates.

As a descriptive reference, independent uniform neuron sets of the observed masked sizes would share about 754 native-agreement neurons and 6,981 joint-product neurons, compared with 1,158 and 7,458 observed. Neurons are not exchangeable in practice; this reference is not a significance test and does not account for shared activation structure.

## 2. Activation validation

The dense MLP activation was reconstructed as `silu(gate_pre) * up`. Positions were sampled evenly from positions 1 through 2047 of documents 0, 1 and 2, with 128 positions per document. Position 0 was excluded. The sparse condition retains 64 neurons per token by absolute activation divided by the atlas scale, with other entries set to zero. The dense condition is a sensitivity check outside the sparse training input format. For the 32k SAE, both inputs were divided by the available per-neuron atlas scale (floored at 1e-4); the 64k SAE received raw values. The exact training-time scale table for the 32k checkpoint is not verified.

TopK encoding used float32 arithmetic with stored BF16 weights, the encoder and decoder biases, and ReLU after the top-32 selection. Nomination excluded N3872 and N13777. A latent entered the discovery screen if it fired at least three times in document 0 and had a valid weight nomination. Repeat evaluation required at least two positive firings and a finite Pearson correlation in each of documents 1 and 2. Correlations were measured against the nominated neuron's raw dense activation in both input conditions.

The complete validation rule required correlations of the same sign, absolute r >= 0.30 in each evaluation document, and an absolute correlation strictly above the median absolute correlation of the controls in each document. Controls comprised 20 neurons sampled from nearby discovery-document activation standard-deviation ranks (+/-128), excluding the target and the two masked neurons, with at least 10 finite control correlations required in each evaluation document. These are descriptive screening thresholds, not significance tests.

| Input | Rule | 32k nominated / repeat eligible / passed | 64k nominated / repeat eligible / passed | Shared passing neurons |
|---|---|---:|---:|---:|
| Sparse64 | Native | 39 / 10 / 1 | 11 / 5 / 1 | 0 |
| Sparse64 | Joint | 421 / 83 / 3 | 191 / 64 / 6 | 0 |
| Dense | Native | 34 / 7 / 0 | 7 / 2 / 0 | 0 |
| Dense | Joint | 359 / 72 / 5 | 154 / 61 / 3 | 0 |

Of the 1,216 nomination records, 304 were repeat eligible and 19 passed both rules. Records can repeat a latent across methods or conditions. In the sparse joint-product condition, the 7,458 shared weight nominations narrowed to 36 shared discovery-stage neurons and four shared repeat-eligible neurons (N2381, N2669, N3412 and N7526). Thus the zero shared passes alone are not strong evidence of general cross-dictionary disagreement: the eligible comparison set was small.

## 3. Fixed-candidate follow-up

The four shared repeat-eligible sparse joint-product neurons defined 12 fixed latent-neuron pairs (seven in 32k, five in 64k). The follow-up used 512 previously unused positions per document, for 1,536 positions total. Document 0 provided the new control ranks; documents 1 and 2 provided the correlation evaluation. No new candidates were added. The original two-firing threshold was retained and a stricter eight-firing threshold preserved the original minimum evaluation firing rate (2/128 = 8/512). The correlation and control criteria were unchanged.

| SAE | Latent | Neuron | Fires doc 1 / 2 | r doc 1 | r doc 2 | Both control medians exceeded |
|---|---:|---:|---:|---:|---:|---|
| 32k | 81 | N7526 | 22 / 50 | 0.219 | 0.031 | No |
| 32k | 1016 | N2669 | 28 / 24 | 0.369 | 0.114 | Yes |
| 32k | 2189 | N2381 | 21 / 24 | -0.193 | 0.250 | Yes |
| 32k | 3660 | N2669 | 26 / 17 | 0.175 | 0.241 | Yes |
| 32k | 4663 | N3412 | 13 / 7 | 0.169 | 0.204 | Yes |
| 32k | 10944 | N2669 | 28 / 14 | 0.364 | 0.214 | Yes |
| 32k | 13044 | N2669 | 7 / 5 | 0.284 | 0.308 | Yes |
| 64k | 5418 | N3412 | 7 / 4 | 0.630 | 0.096 | Yes |
| 64k | 9090 | N2669 | 228 / 229 | 0.126 | 0.034 | No |
| 64k | 32098 | N2669 | 31 / 9 | 0.544 | 0.102 | Yes |
| 64k | 43937 | N2381 | 234 / 228 | 0.086 | 0.206 | Yes |
| 64k | 53243 | N7526 | 306 / 318 | 0.123 | 0.136 | Yes |

All 12 latents had at least two positive firings in each evaluation document; nine had at least eight. Three neurons (N2381, N2669, N7526) had at least one eligible latent in each SAE under the stricter threshold. Ten of 12 latents exceeded both control medians, but no latent reached absolute r >= 0.30 in both documents. Consequently, neither validation threshold produced any passing latent in either dictionary. N3412 did not meet the stricter firing threshold in either dictionary.

The highest minimum absolute correlation across the two documents was 0.284 (32k latent 13044, N2669). Some individual-document correlations were appreciable, but did not repeat at the specified threshold. The expanded sample therefore weakens the explanation that low firing coverage alone accounts for the initial non-validation of these fixed candidates.

## Interpretation and limits

Weight-based screening yields candidate neurons, not feature explanations. The joint product gives broader neuron coverage than native agreement and is less sensitive to reciprocal coordinate scaling, but larger coverage does not establish superior semantic accuracy. In this sample, the selected latent-neuron associations did not consistently reproduce across evaluation documents. This is a bounded negative result rather than evidence that the two dictionaries cannot recover the same features.

The comparison involves one layer, two differently trained checkpoints, and three documents that were also used in earlier work. The follow-up positions are disjoint from the original sample, but the documents are not independent and candidate selection used the earlier evaluation documents. Training overlap is unknown. The scale proxy, reconstructed sparse inputs, finite token coverage, dependence within documents, heuristic controls and descriptive thresholds limit generalization. Neither causal effects nor shared feature semantics were tested. Dictionary width cannot be isolated from normalization or other training differences.

A practical next step for future neuron discovery is to pair weight nominations with firing-frequency screens and cross-document activation checks before investing in semantic explanations. Independent documents and the original training normalization would strengthen such checks. No further run is required for the limited question examined here.

## Reproduction

The exact scripts and result files are in [analyses/sae-l57-cross-dictionary](../../analyses/sae-l57-cross-dictionary/README.md). The results include pinned source revisions, file hashes, token IDs, candidate IDs, and per-latent correlations. The earlier input-sampling analysis addressed a different question: sensitivity to the representation of the SAE input, rather than the consistency of neuron nominations across dictionaries.

Background: [Gao et al., Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) discusses separate evaluation measures for latent feature quality and activation patterns.

## Attribution

**by:** chaewon-research

Local experiment execution and recorded outputs: chaewon-research. SAE training: Alex Casper.
