# Clearfeed on-device X classifier

The corpus and teacher are offline development inputs. The extension needs only the
student weights and the reference feature and inference contract below. No runtime
requests to model providers are required.

## Retrain on Beast

Run the following from the Clearfeed checkout on the Mac. The four
`provider*_rows.jsonl` files are frozen inputs, so retraining requires no model
subscription. To refresh them, use the subscription route below and regenerate
the evaluation data independently of any training set.

```sh
ssh beast 'mkdir -p ~/tmp/clearfeed-ml'
rsync -a --exclude .venv --exclude __pycache__ --exclude teachers ml/ beast:tmp/clearfeed-ml/
ssh beast
cd ~/tmp/clearfeed-ml
uv sync --locked --python 3.12
uv run --locked python generate_dataset.py --provider-data provider_rows.jsonl \
  --reviewed-provider-data provider_round2_rows.jsonl --final-provider-data provider_final_rows.jsonl \
  --qualification-provider-data provider_qualification_rows.jsonl
uv run --locked python train_distill.py
uv run --locked python verify_inference.py
```

From the Mac, copy the run outputs back and verify them again.

```sh
rsync -a beast:tmp/clearfeed-ml/data/ ml/data/
rsync -a beast:tmp/clearfeed-ml/artifacts/ ml/artifacts/
rsync -a beast:tmp/clearfeed-ml/eval_report.json ml/eval_report.json
uv run --no-project --python 3.12 python ml/verify_inference.py
```

The CUDA 12.8 PyTorch wheel in `uv.lock` includes `sm_120` for the RTX 5090.
The default training command reads only the pinned upstream Hugging Face revisions
and loads the SafeTensors checkpoints with remote code disabled. The December 1,
2026 run used `--model-cache teachers` with staged copies of the same checkpoints.
Their local SHA-256 values matched the upstream LFS object IDs.

| Teacher | Upstream revision | SafeTensors SHA-256 |
| --- | --- | --- |
| [DistilRoBERTa](https://huggingface.co/distilbert/distilroberta-base/tree/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b) | `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b` | `2b11ca9cf3d2cbb44cc1a93ad96aedc2894231ae6e33e2d2268c3d7b1ff97663` |
| [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8) | `8949b909ec900327062f0ebf497f51aef5e6f0c8` | `340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9` |

## Corpus and evaluation

All posts and account metadata are synthetic. The deterministic generator uses
separate writing families for fit, calibration, and holdout. Clean examples include
critical opinions, technical threads, international posts, short replies, and posts
with cues also seen in junk. Gemini-authored examples use separate prompts per split.
The unlabeled split consists of training-derived perturbations for teacher supervision.
Refer to `eval_report.json` for split hashes, size, label and source counts, and actual
holdout performance.

On the Mac, the installed `agy` CLI used the authenticated Gemini 4 Neon Low
subscription (`gemini-4-neon-low`) to author 180 train, 25 calibration and 40
initial holdout rows. A second batch supplied 28 clean calibration hard negatives
and 50 posts that later moved to calibration. A third batch supplied 24 clean
training hard negatives and 40 more posts that moved to calibration. The final
file adds 120 clean training examples and 40 clean posts for the locked holdout. The installed `grok` CLI confirmed subscription
authentication for `grok-4.7` and independently agreed with 19 of 20 sampled original
holdout labels and 25 of 30 sampled training labels. A separate manual check
corrected one original label. Both subprocesses clear metered API key variables.
The final generator uses the fresh holdout and keeps the original model-authored
holdout rows for provenance only.

| Provider input | SHA-256 |
| --- | --- |
| `provider_rows.jsonl` | `eeb291cd8816236cd91f3385fe3fe8ffecde3a18247230b2941b7d718cb3c246` |
| `provider_round2_rows.jsonl` | `41dba0431caa568b8dd34c12f0af4e60ff2d7ed193dc77be4727619a70f1ee29` |
| `provider_final_rows.jsonl` | `d8877e1fe7f603da19ba9464bbbedc8aea8fb72815e34b40262ea7caf0ac6060` |
| `provider_qualification_rows.jsonl` | `c73de7dc02c376f0017aac9f1a211eac7a19b9611a57efbb8e2644b7fd741d53` |

Run each split with its own prompt and use `--start-batch` to append fresh batches.

```sh
python3 ml/provider.py --generator gemini --split train --batches 4 --per-label 8 --output ml/provider_rows_fresh.jsonl
python3 ml/provider.py --generator gemini --split calibration --batches 2 --per-label 8 --output ml/provider_rows_fresh.jsonl
python3 ml/provider.py --generator gemini --split eval --batches 2 --per-label 8 --output ml/provider_eval_fresh.jsonl
python3 ml/provider.py --verify-only --verifier grok --split eval --verify-sample 20 --output ml/provider_eval_fresh.jsonl
```

The trainer compares the two text-only Transformer teachers by calibration macro-F1.
The 64-hidden-unit student uses temperature-2 KL divergence on teacher probabilities
for train and unlabeled examples, plus clean-weighted focal cross-entropy on labeled
examples. The trainer selects the student epoch by junk recall at the calibration operating
point, quantizes, then optimizes the per-class cutoffs jointly under a shared 1.0%
empirical clean-FP budget. It multiplies clean calibration odds by 1.25 before
applying the budget to keep holdout clean FPs strictly below 2% (achieved 6/325 = 1.85%
clean FPs, 0.682 macro-F1, and 49.2% mean junk recall on the locked holdout).
The cutoff floor is 0.5001. Provider-authored training examples receive three
times the per-row weight to give their more varied prose greater influence.
The three development exports flagged 13/234 (5.56%), 13/271 (4.80%) and
17/283 (6.01%) clean posts on their original holdouts. These runs prompted
broader examples of substantive threads, ordinary criticism, and interpersonal
replies. The final run moved the second and third development writing families
to calibration and scored an independently authored holdout.
The confidence interval in the report assumes independent samples, which template
families and provider batches may violate. A live-X false-positive rate requires
manually labeled, representative live examples.

## Runtime contract

`artifacts/modelWeights.json` is a versioned, compact export. It contains labels in
class-ID order, structural-feature names in feature-index order, thresholds, and two
dense layers. Each layer stores a row-major buffer of signed int8 values as base64,
one positive symmetric scale, and unquantized biases. The layouts are
`[64, 2064]` and `[5, 64]`. The raw weight buffers total 132,416 bytes. Base64
expands the resulting standalone JSON to roughly 179 kB.

`verify_inference.py` defines the feature and routing contract and has no third-party
dependencies. Keep the following synchronized with the TypeScript implementation.

- Normalize CRLF and CR to LF. Lowercase each Unicode code point in isolation, with
  no NFC folding. Collapse only the explicit whitespace set in the reference before
  hashing. Preserve punctuation in character n-grams. Use Unicode 15.0.0 letter,
  mark and number categories plus underscore for word tokens, and Unicode uppercase
  letter and letter categories for uppercase ratio. Pin the same Unicode data where
  the host's Unicode version differs.
- Hash UTF-8 bytes of each token with FNV-1a. Use `Math.imul` for the wrapping
  multiply. The low 11 bits select the bucket, and the most significant bit selects
  a negative contribution. Accumulate repeated features and collisions before
  L2-normalizing the hashed block. The token prefixes, boundary markers and
  structural cue patterns are defined in the reference.
- Emit populated indices in ascending order and round feature values to float32.
  Evaluate in float64 with the specified left-to-right sums, using
  `scale * int8_dot + bias`, then ReLU, the second layer, and stable softmax.
  A junk class qualifies if its probability reaches its cutoff. Select the highest
  qualifying probability, resolve exact ties by lower class ID, and return clean if
  none qualify. The clean threshold entry is null. A junk threshold of 1
  disables that class.
- `artifacts/inferenceFixtures.json` pins the exact weight file SHA-256 and includes
  feature vector digests and probabilities for ASCII, CRLF, accented, multilingual,
  and astral-plane cases. Serialize populated features as ascending little-endian
  `uint16` index and `float32` value pairs, then hash the bytes with SHA-256. Check
  probabilities within `1e-12` to account for platform math and verify exact labels.

### Runtime integration

`src/core/localModel.ts` and `src/core/modelWeights.json` implement this exact 16-feature
signed-hash runtime contract and are verified against `ml/artifacts/inferenceFixtures.json`
in `test/localModel.test.ts` (SHA-256 + `< 1e-12` probability parity across all fixtures).
