# Clearfeed model export contract

The runtime imports `src/core/modelWeights.json` at build time. The bundled v1 artifact is a calibrated int8 neural student distilled from `ModernBERT-base` on Beast (RTX 5090) via `ml/train_distill.py` (~178 kB JSON, zero network I/O, exact Python-to-TypeScript parity verified against `ml/artifacts/inferenceFixtures.json`).

| JSON field | v1 value or shape |
| --- | --- |
| `version` | Integer `1` |
| `feature_version` | `"clearfeed-fnv1a-utf8-v1"` |
| `hash_buckets` | `2048` (power-of-two signed hashing buckets) |
| `structural_features` | Exact ordered list of 16 structural feature names below |
| `labels` | `["clean", "ai_slop", "ragebait", "engagement_farm", "spam_bot"]` |
| `thresholds` | `[null, t_ai_slop, t_ragebait, t_engagement_farm, t_spam_bot]` calibrated probabilities in `[0, 1]` |
| `layer1` | `{shape: [64, 2064], scale, weights_b64, bias}` — output-major signed int8 base64 tensor |
| `layer2` | `{shape: [5, 64], scale, weights_b64, bias}` — output-major signed int8 base64 tensor |

Use signed int8 weights in `[-127, 127]`, zero point zero. For output row `j`, compute `scale * dot(int8_row[j], input) + bias[j]`. Apply ReLU after layer 1, then softmax after layer 2. Non-clean classes compete by raw probability after clearing their own calibrated threshold (`>= thresholds[i]` with `thresholds[i] < 1`); otherwise the prediction is `clean`.

## Lexical projection (`clearfeed-fnv1a-utf8-v1`)

Normalize `\r\n` and `\r` to `\n`, lowercase per Unicode code point (avoiding contextual final-sigma drift between Python and JavaScript), collapse explicit Unicode whitespace runs to a single ASCII space, and trim edge spaces. Extract word tokens (`[\p{L}\p{M}\p{N}_]+`), emitting unigrams (`w:<tok>`) and bigrams (`w2:<t1> <t2>`), plus code-point character n-grams of lengths 3–5 (`c:<gram>`) over `^<canonical>$`. Hash UTF-8 bytes with unsigned 32-bit FNV-1a (`2166136261` / `16777619`). Map `bucket = hash & (B - 1)` and signed increment `sign = (hash & 0x80000000) ? -1 : 1`. L2-normalize non-zero bucket counts and cast each entry to IEEE-754 float32 (`Math.fround`). Append non-zero float32 structural values at indices `B .. B + 15`.

## Structural columns (16 features)

Matches `ml/verify_inference.py` and `extractStructuralFeatures(post, account?)` in `src/core/localModel.ts`:

`log1p_char_len`, `uppercase_ratio`, `exclamation_count`, `question_count`, `emoji_count`, `hashtag_count`, `mention_count`, `has_thread_cue`, `has_dm_cta`, `has_ai_opener`, `line_break_density`, `is_reply`, `has_link`, `log1p_followers`, `follow_ratio`, `blue_verified`.

## Runtime and taste

`inferLocalModel(post, account?, personalWeights?, now?)` returns `{label, confidence, accepted, probabilities}`. `compileLocalModel(weights)` validates and transposes the tensors once, then returns an inference function with the same signature. Inference uses synchronous arithmetic and performs no I/O.

`TASTE_KEY` is `clearfeed_taste_v1`. `loadPersonalWeights()` reads the local head. `setTasteVote(handle, post, account, vote)` accepts `fine`, `spam` or null and returns the updated head. For a repeated handle the most recent vote replaces its contribution. Clearing the vote removes the contribution. Up to 64 local votes contribute normalized structural vectors, each scaled by ±0.25. The resulting clean-logit adjustment is capped at ±0.75. Stored taste vectors contain no post text. `sanitizePersonalWeights(value)` reconstructs the head after a storage-change event.

## Settings and receipt integration

Use `DEFAULT_SETTINGS()`, `sanitize(raw)`, `loadSettings()`, `saveSettings(next)` or `updateSettings(mutator)` from `src/shared/settings.ts`. The key is still `settings_v4`. The new defaults enable local AI, high-signal replies and the thread reader. Ragebait and engagement use `collapse`. Finite feed and vanity hiding start off. The feed limit starts at 35 and clamps to an integer from 10 through 200. The default home tab starts at `off`. The other options are `following` and `list`. The list URL starts empty and accepts an HTTPS x.com list permalink.

From `src/shared/receipt.ts`, call `computeWeeklyReceipt(await loadReceipt(), Date.now())` for `{totals, minutesSaved}`. `RECEIPT_KEY` is `clearfeed_receipt_v1`. Subscribe to local storage changes for live updates. Buckets are keyed by UTC YYYY-MM-DD. Totals contain `slopHidden`, `ragebaitHidden`, `engagementHidden`, `farmsHidden`, `countryHidden`, `finitePauses` and `postsSeen`. Each filtered post counts once per document session. Estimated savings use six seconds per filtered post. The content runtime calls `recordReceipt(counter)` and batches writes through `flushReceipt()`.

In the content script, listen on `window` for `clearfeed:finite-pause`. Event detail supplies `{seen, limit, unlock()}`. Call `unlock()` once to grant 15 additional unique posts. A late-mounted UI can call `getFinitePause()` from `src/content/focus.ts`. High-priority reply articles have `data-cf-priority="high"`.
