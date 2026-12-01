# Clearfeed Mini-Jev v2

Five binary heads score phishing/scams and impersonation, automated spam,
AI slop, engagement bait and ragebait in parallel. Multiple heads can trigger
on the same post. Clean rows carry five zero labels. The bundled student is a
4096-bucket signed hash projection plus 26 structural features, a packed int8
128-unit MLP, and LightGBM residual trees for phishing and spam. The extension
loads only the exported weights. [Runtime contract](../../docs/model-contract.md)

## Data

The offline generator combines the frozen v1 labeled corpus, the staged
OpenPhish and Blocked for AI Reply snapshots, UCI SMS examples, benign public
links and builder handles, and split-specific authored scenarios. The
`data/manifest.json` records input and output digests. It pins 5,498 train,
2,694 calibration, 1,123 locked eval and 650 unlabeled rows. The generated
JSONL files are reproducible and ignored by Git. Source provenance, weak-label
assumptions and the pinned UCI archive digest are documented alongside the
inputs. [Sources](sources/README.md)

Generate using the official UCI ZIP described in the sources note. The generator
reads local files only and audits cross-split text, URL, tenant, handle and
writing-family identities. Never open the URLs in the OpenPhish snapshot.

```sh
python3 ml/v2/generate_dataset.py --sms-archive /path/to/pinned/sms.zip
```

## Fit and evaluate on Beast

Use the existing `~/tmp/clearfeed-ml/.venv` and `teachers/modernbert` cache. In
that directory, the layout is `v2/` alongside the frozen v1 `artifacts/`,
`verify_inference.py` and `eval_report.json`. Copy the v2 sources and generated
fit splits there. Keep the eval file separate until the fit export freezes.

```sh
uv pip install --python .venv/bin/python --no-deps --only-binary=:all: --require-hashes -r v2/requirements.txt
.venv/bin/python v2/train_distill.py --mode fit
.venv/bin/python v2/train_distill.py --mode eval
```

Fit fine-tunes the cached ModernBERT-base teacher with binary cross-entropy
and focal BCE. The student learns from the labeled rows and teacher outputs.
LightGBM fits depth-four residuals on the structural inputs and quantized MLP
logits. Temperature fitting and empirical risk-constrained cutoffs use the
calibration split. Eval checks the frozen export and fit-split digests before
scoring the holdout. The report compares the original v1 artifact and v2 on
the same rows and retains the historical v1 headline numbers for context.

The locked export met the clean false-positive limits per targeted head and
across all heads. It caught 150 of 182 phishing examples (82.42%) and 121 of
251 spam examples (48.21%), below the 90% and 80% recall targets. Shared-head
macro-F1 on the 1,123-row holdout moved from 0.519610 to 0.522752. The legacy
macro-F1 including clean on the original 573 rows moved from 0.681950 to
0.553193. The quality targets remain unmet. [Locked evaluation](eval_report.json)

## Verify in the worktree

Copy the trained weights into `ml/v2/artifacts/modelWeights.json` and
`src/core/modelWeights.json`, and copy `eval_report.json` into `ml/v2/`.

```sh
python3 ml/v2/verify_inference.py --write-fixtures
python3 ml/v2/verify_inference.py
bun run check
bun run e2e
bun scripts/benchmark-local-model.ts
```

The JavaScript benchmark uses the locked corpus for timing and runs both the
pinned v1 and current v2 runtimes in Bun and Chromium. It measures warm
end-to-end inference including feature extraction. See the [evaluation
report](eval_report.json) for results and sample limits.
