# ResearchOS-v2 — Latent Memory Compression

> Can transformer encoder hidden states be stored as memory — and
> compressed 256 → 128 — without breaking the decoder?

A research prototype, not a library. Paused Aug 2026 — the results
below stand as measured; no new training was done for this tidy.

## The question

Normal RAG stores **text** and re-encodes it on every query. This
project asks whether you can instead store **encoder hidden states**
once, retrieve them later, and feed them straight to the decoder —
and whether you can compress those states so the decoder does not
have to attend to 256 tokens per memory.

The bottleneck this project found is not storage. It is **decoder
attention cost** — and, once you compress, **decoder interpretation**.

## Two experiments in one repo

### A. Hidden-state RAG

Encode chunks once with Flan-T5-base, store their final-layer
encoder hidden states in Qdrant, retrieve by embedding, and feed the
hidden states directly to the frozen decoder.

```
query hidden states + retrieved memory hidden states
+ answer-framing hidden states
    ↓ concatenation
frozen T5 decoder
```

Finding: the decoder *can* read retrieved hidden states. It sometimes
retrieves exact facts, sometimes paraphrases, occasionally better
than text RAG. But exact propositions are often lost — the decoder
returns a nearby concept in the right semantic neighbourhood
("semantic computation engine" for "reusable semantic computation
artifacts"). See `docs/experiment-log.md`.

Key control: only the **final encoder layer (layer 12)** is
decoder-readable. Layers 6 and 11 produced repetitive degeneration.
Intermediate layers carry information, but not in a form the decoder
can consume directly.

### B. Perceiver latent compression (the main result)

```
256 encoder states [256, 768]
    ↓ 128 learned latent queries, cross-attention
128 compressed states [128, 768]
    ↓ frozen T5 decoder
```

Model: Flan-T5-base (250M). Encoder and decoder frozen.
**Only the compressor is trained.** Loss (MSE-only run):
`MSE(teacher decoder hidden, student decoder hidden)`.

Later runs used a hybrid loss:
`KL(student logits || teacher logits, T=2) + 1000 × MSE(decoder hidden)`.

## Results

### MSE-only training (AG News, 3,600 steps, epoch 0)

Training loss 0.162 → 0.030, still improving, no plateau when stopped.
Single run, not averaged over multiple runs.

| metric | value |
| --- | --- |
| Decoder hidden-state MSE | **0.020** |
| Cosine similarity (decoder hidden) | **0.929** |
| Teacher / student decoder norm | 10.41 / 9.81 |
| Top-1 token agreement (teacher-forced) | 59% |
| Top-5 token agreement (teacher-forced) | **81%** |
| Top-5 overlap | 35% |
| Logit MSE | 16.77 |
| KL divergence | **1275** |
| Teacher / student entropy | 2.79 / 2.35 |
| Free generation, student | **blank** (teacher-forced decoding sensible) |

### Hybrid KL + MSE training (Wikipedia, 50,000 samples ≥ 256 tokens)

The AG News run turned out to be contaminated: many sequences were
shorter than 256 tokens, so the compressor learned on padded inputs.
The dataset was changed to Wikipedia, filtered to sequences with
≥ 256 tokens, truncated to 256.

| metric | value |
| --- | --- |
| KL divergence | ~5000 → **~2200 plateau** |
| Decoder hidden MSE | ~0.03–0.05 |
| Deeper Perceiver (depth 2) | no improvement over single cross-attention |
| 192 latents (vs 128) | no improvement |
| 256 latents | worse — KL ~5300 |

A separate 5k-step hybrid check reported KL 437.7 with
hidden MSE 0.0159 and cosine 0.9519 — see `RESULTS.md` for why that
number is **not** merged with the ~2200 plateau above (different
run, different evaluation window).

### What the numbers mean

Hidden states match (MSE 0.020, cosine 0.93). Vocabulary behaviour
does not (KL 1275, blank free generation). The project's own
conclusion, kept verbatim in spirit:

> Hidden-state reconstruction ≠ language-behaviour reconstruction.
> Meaning survives, precision degrades.

That pattern held across superposition, token-dropping (50% removal
still usable, 75% degraded, 100% collapsed), and learned
compression. The next experiment, already written down in the logs,
is the hybrid loss above — and the plateau at KL ~2200 suggests the
bottleneck is the training objective / decoder alignment, not
compressor capacity: deeper blocks and more latents did not move it.

Controls that were verified: identity mapping (compressor bypassed)
gives KL ≈ 0 and MSE = 0, so the decoder path, the KL implementation,
and the teacher/student pipeline are correct. Gradient norms showed
no vanishing gradients.

Full tables, per-run numbers, and the two numbers that disagree
between log files are in [`RESULTS.md`](RESULTS.md). Raw logs are in
`docs/raw-logs/` — nothing in the tables above is averaged or
smoothed beyond what the logs state.

## Repo layout

```
research_os/
  config.py            # flan-t5-base, layer 12, chunk 256/32, top_k 2
  models.py            # loads Flan-T5 + bge-small-en-v1.5 (import-time)
  ingest.py            # PDF → chunks → dense + hidden states → Qdrant
  chunking.py          # tokenizer-based chunking (256/32)
  qdrant_store.py      # local Qdrant store (./qdrant_data, recreated on run)
  retrieve.py          # hybrid retriever: dense → BM25 rerank
  generate.py          # hidden-state RAG, concatenation only (working path)
  generate_modified.py # hidden-state superposition path (mostly failed — kept)
  evaluate.py          # RAG eval (known bug: passes dicts where strings are expected)
  test_*.py            # smoke-test scripts, need Qdrant running
  experiments/
    compressor_v1_mse_only.ipynb   # canonical v1 (AG News, MSE-only)
    Compressor_v2.ipynb            # canonical v2 (hybrid, Wikipedia)
    archive/                       # superseded notebook variants
  notebooks/
    Compressor_v3.ipynb            # canonical v3 (deeper Perceiver, Wikipedia)
  data/pdfs/readme_text.pdf        # demo corpus for the RAG path
docs/
  experiment-log.md    # layer-12 finding, chunking bug, beam collapse, etc.
  raw-logs/            # result1.txt, compression_results.txt — verbatim
```

**Important:** the compressor class (`PerceiverCompressor`,
`PerceiverBlock`) currently lives only in the notebooks, not in any
`.py` file. Extracting it into `research_os/compressor.py` is the
planned next step, not done in this tidy.

## How to reproduce (the RAG path)

```bash
pip install -r requirements.txt
# needs Docker Qdrant, or a local Qdrant at ./qdrant_data
docker run -d --name qdrant_server -p 6333:6333 -p 6334:6334 \
  -v qdrant_data:/qdrant/storage qdrant/qdrant:latest

cd research_os
python ingest.py        # ingests data/pdfs/readme_text.pdf
python test_hidden.py   # hidden-state RAG smoke test
python test_generation.py  # text-RAG baseline smoke test
```

The compression training itself is in the notebooks under
`research_os/experiments/` and `research_os/notebooks/` — there is
no training script in `.py` yet, and no optimizer / learning-rate /
batch-size record was kept. Do not treat the numbers above as
reproducible from a single command; they are reported as logged.

## Limitations — read before citing

- Compression eval is a **single run, not averaged**. Sample size is
  not documented in the logs.
- Free generation from the compressed representation is **poor**;
  teacher-forced decoding works. The headline cosine/MSE numbers do
  not imply working generation.
- The MSE-only run was trained on AG News with padding contamination;
  the Wikipedia runs are the cleaner ones, and they plateau at
  KL ~2200.
- The astrophysics / semantic-interference PDFs discussed in
  `docs/experiment-log.md` are not in this repo.
- `evaluate.py` has a known bug (see layout above).

## Related work

Perceiver (latent bottleneck), Gist tokens, AutoCompressors — the
idea of compressing context into learned latents is not new here;
this repo tests it specifically as *decoder-readable hidden-state
memory* for Flan-T5, and measures where it breaks.

## License

MIT — see `LICENSE`.
