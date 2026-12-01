# ResearchOS-v2 — Results

Consolidated from the repo's own logs, 30 Nov 2026. Every number
below cites its source file. Nothing here is averaged, smoothed,
or merged across runs unless the log says so.

Sources (all preserved verbatim in `docs/raw-logs/` or `docs/`):
- `docs/raw-logs/result1.txt` — raw run log, the primary source.
- `docs/raw-logs/compression_results.txt` — cleanest written summary.
- `docs/experiment-log.md` — hidden-state RAG experiments.
- Old `README.md` / `till_now.md` — same text as each other; used
  only where it matches the logs above.
- `docs/archive/notes/llm-advice-mse-vs-kl.txt` — **not a source.**
  Pasted outside LLM advice about MSE vs KL. Cited nowhere below.

---

## 1. The question

Can Flan-T5-base encoder hidden states be stored as memory and
fed to the decoder later, instead of re-encoding text (RAG)?
And can they be compressed 256 → 128 so decoder attention cost falls?

Model throughout: `google/flan-t5-base` (250M), encoder and decoder
frozen. Embedding model for retrieval: `BAAI/bge-small-en-v1.5`.
Encoder layer used: **12 (final)** — see §4.

---

## 2. Hidden-state RAG (no compression)

Source: `docs/experiment-log.md`, `docs/raw-logs/result1.txt`.

Method: query hidden + retrieved memory hidden + answer-framing
hidden, concatenated, fed to the frozen decoder
(`research_os/generate.py`, `DROP_FACTOR = 4` token dropping,
`num_beams = 1`).

| observation | source |
| --- | --- |
| Decoder generates coherent output from retrieved hidden states; sometimes exact facts, sometimes paraphrases, occasionally better than text RAG | experiment-log §1 |
| Exact proposition often lost: target "reusable semantic computation artifacts" → "semantic computation engine", "persistent state", "semantic architecture", "encoder" | result1.txt, experiment-log §8 |
| Proposition retrieval *sometimes* works: "What are the advantages?" → "The encoder runs once during ingestion instead of every query." | experiment-log, proposition section |
| Top_k scaling on the 12-chunk README corpus: top_k 2, 5, 10 stable; top_k 12 → semantic abstraction drift ("Latent semantic memory is a semantic computation artifact that can be reused and reused.") | experiment-log §6 |
| Beam search collapses to "." with 3–4 distant chunks; hidden states numerically healthy (std ≈ 0.14, max abs ≈ 0.9, no NaNs). Disabling beam search restores coherent output ("a system of atoms interacting with each other") | experiment-log §9–10 |
| Mean pooling retrieved hidden states → collapse to "a" (std ≈ 0.06) | result1.txt, experiment-log |
| Additive superposition → astronomy-adjacent outputs ("planetary", "astronomes" for "What are galaxies?") but not the correct definition; norm explodes with more memories (avg norm 1.5 → 2.4 → 4.5 → 9.3 as memories accumulate unnormalised) | result1.txt, experiment-log |
| Truncation fusion (query+memory+answer truncated to query length) gave astronomy outputs once, then failed to replicate on the README corpus ("The concept of the concept…", "A re-design") | experiment-log, truncation re-evaluation |
| Padding replication failed: "a) a b) a c) d) a…" | result1.txt |

Conclusion from the logs: concatenation is the reliable composition
mechanism; superposition preserves domain, not propositions.

---

## 3. Token dropping (no learned compressor)

Source: old README / `result1.txt`.

256 encoder tokens, drop every nth token:

| drop | output for "Why does this architecture avoid repeated encoder computation?" |
| --- | --- |
| none | "The encoder is a persistent semantic computation engine." |
| 2× (128 tokens) | "The encoder is a hidden representation." |
| 3× | "The encoder is able to encode a single word in a single byte" |
| 4× | "The encoder is a single-bit encoder…" |

Log conclusion: at least 50% token reduction is possible; token
dropping proves redundancy exists, not optimal compression.

---

## 4. Layer finding (important — do not lose this)

Source: `docs/experiment-log.md` §2.

| encoder layer | result |
| --- | --- |
| 6 | repetitive degeneration |
| 11 | repetitive degeneration |
| 12 (final) | coherent generation |

Verified: `hidden_states[12] == last_hidden_state`, mean difference 0.
Log interpretation: intermediate layers carry information but are
not decoder-readable; the final layer is a decoder-interface
representation. "Information-bearing ≠ decoder-consumable."

This is why `config.py` sets `ENCODER_LAYER_INDEX = 12`.

---

## 5. Chunking bug (affects early results — read before trusting §2)

Source: `docs/experiment-log.md` §3–4.

Chunking was accidentally **word-based instead of tokenizer-based**.
Expected 512-token chunks; actual chunks were 1000–1500+ tokens,
spanning 3–4 PDF pages, mixing formulas, references, methods and
results. The log reattributes much early degradation to oversized
chunks + semantic contamination + attention dilution, not to
hidden-state reuse itself. Current `chunking.py` is tokenizer-based
(256 tokens, overlap 32) — the fix, not the bug.

---

## 6. MSE-only compressor training (v1, AG News)

Source: `docs/raw-logs/result1.txt` (epoch 0 log, 3,600 steps),
`docs/raw-logs/compression_results.txt`.

- Architecture: `PerceiverCompressor`, single cross-attention,
  128 learned latents, `[256,768] → [128,768]`.
- Dataset: AG News. **Contamination found later:** many sequences
  were < 256 tokens, so the compressor learned on padded inputs.
- Loss: `MSE(teacher decoder hidden, student decoder hidden)`.
- Training log (running average, every 100 steps):
  0.162 → 0.048 (100) → 0.038 (500) → 0.034 (1500) → 0.030 (3000)
  → 0.029 (3600). Interrupted, no plateau.

### Evaluation — single run, not averaged

| metric | value | source |
| --- | --- | --- |
| Decoder hidden MSE | 0.020 | result1.txt, compression_results.txt |
| Cosine similarity | 0.929 | result1.txt (0.9292904734611511) |
| Teacher / student decoder norm | 10.41 / 9.81 | result1.txt |
| Top-1 agreement (teacher-forced) | 59% | old README |
| Top-5 agreement (teacher-forced) | 81% (0.80859375) | result1.txt |
| Top-5 overlap | 35% (0.35) | result1.txt |
| Logit MSE | 16.77 | result1.txt |
| KL divergence | 1275.94 | result1.txt |
| Teacher / student entropy | 2.79 / 2.35 | result1.txt |
| Teacher logits mean / std | -18.82 / 6.80 | result1.txt |
| Student logits mean / std | -20.45 / 5.77 | result1.txt |
| Teacher logits min / max | -92.14 / 5.43 | result1.txt |
| Student logits min / max | -64.05 / -0.18 | result1.txt |
| Free generation, student | blank; teacher-forced sensible | old README, result1.txt |

Single-run hidden-state check in the same log:
encoder hidden mean 0.0079 / std 0.144; compressed mean -0.0012 /
**std 1.006**. See §9 — this conflicts with the matched-std claim
in `compression_results.txt`.

---

## 7. Hybrid KL + MSE training (v2, Wikipedia)

Source: `docs/raw-logs/result1.txt`, `compression_results.txt`.

- Loss: `KL(student || teacher, T=2) + 1000 × MSE(decoder hidden)`.
- Dataset change: `wikimedia/wikipedia 20231101.en`, 50,000 samples,
  filtered to `len(tokenizer(text)) >= 256`, truncated to 256.
  All samples contain 256 real encoder tokens.
- Architecture: `PerceiverCompressor`, cross-attention (+ self-attention
  / FFN in later variants), 128 latents, temperature 2.0.

### 7a. The 5k-step check (result1.txt)

Averaged over 100 steps, temperature 2:

| metric | value |
| --- | --- |
| Hidden MSE | 0.0159 |
| Cosine | 0.9519 |
| Teacher / student norm | 11.09 / 10.72 |
| Top-1 | 0.5777 |
| Top-5 | 0.7016 — note: this definition compares all top-5 of student vs teacher, **not** the §6 definition (teacher top-1 in student top-5) |
| Top-5 overlap | 0.5717 |
| **KL** | **437.73** |
| Teacher / student entropy | 3.37 / 3.87 |
| Teacher / student logit mean | -19.55 / -19.83 |
| Teacher / student logit std | 6.78 / 6.00 |

### 7b. The Wikipedia plateau (compression_results.txt)

| stage | KL | MSE |
| --- | --- | --- |
| Start (AG News checkpoint on Wikipedia) | ~5000 | 0.05 |
| 2k steps | ~3600 | 0.05 |
| 3k steps | ~2700 | 0.05 |
| 4.6k steps | ~2200 | 0.05 |
| Converged | **~2200** | **~0.03–0.04** |

### 7c. Capacity ablations (compression_results.txt)

| change | result |
| --- | --- |
| Deeper Perceiver, depth 2 (PerceiverBlock: cross-attn + self-attn + FFN, 12 heads) | KL ~2200, MSE 0.03–0.04 — no improvement. Two full epochs: loss 2098 → 2327 → 2412 (epoch losses, KL ~2061–2373, MSE 0.037–0.040) |
| Latents 128 → 192 | KL ~2200, MSE 0.03–0.04 — no improvement |
| Latents 256 | worse — started ~8000, converged KL ~5300, MSE 0.0716 |
| Increased LR, loosened clipping, 1k steps each on 192-latent checkpoint | no breakthrough |

Log conclusion: the plateau is not compressor capacity. The
remaining hypothesis is the training objective / decoder alignment.

### 7d. Controls verified (compression_results.txt)

- Identity test (compressor bypassed, `compressed = teacher.clone()`):
  KL ≈ 0, MSE = 0, loss ≈ -5e-6. Decoder path, KL implementation,
  and teacher/student pipeline are correct.
- Gradient inspection after `loss.backward()`: latents ~60–200,
  cross-attention ~100–500, self-attention ~400–7000, feedforward
  ~2000–18000. No vanishing gradients.
- Hidden-state statistics (Wikipedia runs): teacher mean ≈ 0,
  std ≈ 0.14, avg token norm ≈ 3.8; compressed mean ≈ 0,
  std ≈ 0.14, avg norm ≈ 3.7–3.8. Distributions matched closely.

---

## 8. Generation status (all runs)

| mode | teacher | student (compressed) |
| --- | --- | --- |
| Teacher-forced decoding | sensible | sensible |
| Free / autoregressive generation | normal | **blank / poor** |

This held across MSE-only and hybrid runs. The logs attribute it
to a generation-path bug and/or teacher-forcing vs autoregressive
mismatch, not to compression failure — but it is **unresolved**,
not proven. Do not claim it is only a bug.

---

## 9. Numbers that disagree — do not merge these

### (a) Hybrid KL: 437 vs ~2200

- `result1.txt`: KL **437.73** after 5k hybrid steps (T=2,
  averaged over 100 steps).
- `compression_results.txt`: hybrid KL plateaus at **~2200**
  on Wikipedia after 4.6k steps.

These are different runs / different evaluation windows. The 437
number is not the converged Wikipedia result. Do not report a
single "hybrid KL" without saying which run it is.

### (b) Compressed hidden std: 1.006 vs ~0.14

- `result1.txt` single-run check: compressed std **1.006**
  vs encoder std 0.144, with decoder hidden MSE still 0.02.
  The log's own note: "we are giving wildly different encoder
  hidden states to the decoder yet it produces almost same decoder
  hidden states."
- `compression_results.txt`: compressed std **≈ 0.14**, matched
  to teacher, avg norm 3.7–3.8 vs 3.8.

Different checkpoints / different stages. Do not claim
"compressor outputs match encoder statistics" as a settled fact
without this caveat.

### (c) Top-5: 81% vs 70%

- §6 (MSE-only): Top-5 agreement 81% = teacher top-1 token is in
  student top-5.
- §7a (hybrid): Top-5 70.16% = comparing all top-5 of student
  vs teacher. Different definition. Do not compare them directly.

---

## 10. What was NOT recorded (do not invent)

- Optimizer, learning rate, batch size, weight decay for any run.
- Eval sample size (N) for the compression metrics — "single run,
  not average" is stated in `result1.txt`.
- Which exact checkpoint file produced which numbers (see
  `INSTRUCTIONS.md` Step 0 — verify on your laptop before
  deleting any `.pt`).
- The astrophysics / semantic-interference PDFs — discussed in
  the logs, not present in the repo.
- Any train/validation split for the compressor runs.

---

## 11. Current interpretation (from the logs, not added)

Across superposition, token dropping, and learned compression:

> Meaning survives, precision degrades.

Transformer representations preserve semantic regions more robustly
than exact lexical / propositional structure. The remaining
challenge is preserving vocabulary-level behaviour and generation
quality, not preserving semantic content. The next experiment
written in the logs: resume training and test whether MSE ↓ drives
token agreement ↑, or whether agreement stalls — if it stalls,
the hybrid KL loss is the fix, and the plateau at KL ~2200 says
even that may not be enough.
