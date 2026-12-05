# Decoder unfreeze — baseline and Step 1 results

ResearchOS-v2: record of the decoder-unfreeze training run, 5 December 2026.

## Purpose of the run

The compressor in ResearchOS-v2 compresses a 256-token input into 128 latents for a Flan-T5-base decoder. The hidden states reconstruct well — decoder mean squared error (MSE) 0.020, cosine 0.929, top-5 81% in the earlier tidy results — but language behaviour does not: with the decoder frozen, the Kullback–Leibler divergence (KL) plateaus at about 2200 on true 256-token Wikipedia data, no matter which compressor is used (v2 single cross-attention, v3 depth-2 PerceiverBlock, and 192-latent variants all landed around 2060–2370), and free generation is blank.

This run tested the natural next step: whether adapting the decoder, rather than the compressor alone, would move that KL floor.

## What was trained

The experiment ran in the `decoder_unfreeze` Colab notebook (T4 GPU), using the v2 hybrid compressor checkpoint.

- **Baseline:** no training. The frozen decoder was evaluated on compressed latents to record the starting point.

- **Step 1:** only the decoder's final LayerNorm and language-model (LM) head were unfrozen and trained with cross-entropy (CE) loss for 500 steps at learning rate 1e-5, batch size 1. Checkpoint saved as `decoder_calib_step1.pt`.

- **Step 2 (planned, not run):** LoRA (rank 8) on the decoder, trained with CE plus reverse KL. See the verdict below for why it was not run.

For reference, the original compressor training used loss KL (temperature 2) + 1000 × MSE, AdamW at 1e-5, Wikipedia 50k, batch size 8, for 3 epochs.

## Baseline results

Baseline run: 5 December 2026, n = 5 Wikipedia texts, evaluated at 256 tokens.

| Metric | Baseline |
|---|---:|
| KL | 1412.15 |
| Hidden MSE | 0.0554 |
| Cosine | 0.8922 |
| Top-1 | 0.1703 |
| Top-5 | 0.4680 |
| Blank rate | 0.80 |
| Teacher entropy | 0.18 |
| Student entropy | 1.42 |

The baseline reproduced the frozen-decoder failure: 4 of 5 student generations were blank, and the student was far less certain than the teacher (entropy 1.42 against 0.18). The KL of 1412.15 sits below the longer-run plateau of about 2200, which is expected variance at n = 5 rather than an improvement.

## Step 1 results

Step 1 run: 5 December 2026, 500 steps.

The code was reviewed after the run and was correct. The trainable parameter count proves only the intended parts were unfrozen:

| Component | Trainable parameters |
|---|---:|
| LM head | 24,674,304 |
| Final LayerNorm | 768 |
| **Total** | **24,675,072** |

The model really did train — loss was logged through the run, the checkpoint was saved, the weights moved, and the after-training evaluation changed slightly. It just barely learned:

| Metric | Baseline | After Step 1 | Change |
|---|---:|---:|---:|
| KL | 1412.15 | 1326.43 | about 6% down |
| Hidden MSE | 0.0554 | 0.0553 | almost none |
| Top-5 | 0.4680 | 0.4734 | almost none |
| Blank rate | 0.80 | 0.80 | none |
| Student entropy | 1.42 | 1.69 | worse |

CE loss stayed essentially flat, from 7.23 at step 0 to 7.19 at step 499, bouncing between about 5.9 and 7.4 throughout.

## Verdict

Step 1 did not move the floor. Training only the head and final norm can recalibrate the output a little, but it cannot fix latents that sit off the manifold the decoder expects. The low learning rate (1e-5), 500 steps at batch size 1, and a different text at each step also gave it very little signal to learn from. One minor code note: `model.train()` leaves dropout on, which adds training noise, but that was not the main cause.

The stop rule set in the notebook therefore triggered: because KL barely moved in Step 1, Step 2 (LoRA, CE + reverse KL) was not run.

## Status

- Baseline: run and recorded above.
- Step 1: run, reviewed, and recorded above.
- Step 2: not run, by the stop rule.
- Open question recorded at the end of this run: whether retraining the compressor and decoder together with CE would be a better option than adapting the decoder alone.
