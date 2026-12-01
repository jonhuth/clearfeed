# Clearfeed model export contract

The runtime imports `src/core/modelWeights.json` at build time. The bundled bootstrap uses four hand-set hidden units and a strong clean prior. Its confidence values come from softmax over illustrative logits. They have no empirical calibration. The training worker replaces this file with a validated export.

| JSON field | v1 value or shape |
| --- | --- |
| `version` | Integer `1` |
| `vocabHashBuckets` | Positive integer B |
| `ngramConfig` | `{"charMin":3,"charMax":5,"wordMin":1,"wordMax":2}` |
| `structuralFeatureNames` | Ordered, unique subset of the feature names below. Length S |
| `layer1` | `{weights, scales, bias}`. H × (B + S) signed integers in a flat output-major array. H positive float scales and H float biases |
| `layer2` | Same object. 5 × H output-major weights, five positive scales and five biases |
| `classThresholds` | Object keyed by all five exact class names, each a finite probability in [0, 1] |

Use signed int8 weights in [-128, 127], zero point zero. For output row j, compute `scale[j] * dot(int8_row[j], input) + bias[j]`. Apply ReLU after layer 1, then softmax after layer 2. Output row order is `clean`, `ai_slop`, `ragebait`, `engagement_farm`, `spam_bot`. A winning class reaches its threshold using a greater-than-or-equal comparison.

## Lexical projection

Take the first 512 UTF-16 code units of the raw text, normalize NFKC and lowercase using Unicode default case conversion. Enumerate character n-grams of three through five Unicode code points over the whole normalized string, including spaces and punctuation. Extract maximal runs of Unicode Letters, Numbers or underscore for words. Emit every word and every adjacent pair with one ASCII space between the two words. Hash UTF-8 bytes including the prefix `c:` for character grams or `w:` for word grams. Use FNV-1a with initial state 2166136261, multiplier 16777619, wrapping to unsigned 32 bits after every byte. The index is `hash % B`. Set each hit to 1, including collisions. Append structural values at indices B through B + S − 1.

At B = 101, input `Ａé 🧵!` activates buckets 7, 13, 18, 31, 53 and 61. Input `a b` activates 43, 80, 84 and 88.

## Structural columns

The feature extractor uses the raw 512-code-unit prefix. The exported `extractStructuralFeatures(post, account?, now?)` in `src/core/localModel.ts` is the reference for the hook expressions and missing-value handling. Each feature ranges from zero through one for valid X counts. Missing metadata contributes zero.

| Name | Value |
| --- | --- |
| `capsRatio` | ASCII uppercase divided by ASCII letters |
| `exclamationDensity`, `questionDensity` | ASCII mark count × 20 divided by text length, capped at 1 |
| `threadHook` | Thread opener, numbered thread or thread emoji |
| `emojiDensity` | Extended pictograph count × 8 divided by text length, capped at 1 |
| `aiHook`, `rageHook`, `engagementHook`, `repostHook`, `spamHook` | Binary phrase matches |
| `quoteDunk` | Quoted post with a disparaging phrase |
| `followerShare` | Followers / max(1, followers + following), a bounded follower-to-following ratio |
| `accountAgeYears` | Age as a fraction of five 365.25-day years, clamped to [0, 1] |
| `isReply` | Presence of an in-reply-to post ID |
| `blueReplyEngagementShare` | For a blue-verified author's reply, replies received / max(1, replies received + likes). Other posts contribute zero |

## Runtime and taste

`inferLocalModel(post, account?, personalWeights?, now?)` returns `{label, confidence, accepted, probabilities}`. `compileLocalModel(weights)` validates and transposes the tensors once, then returns an inference function with the same signature. Inference uses synchronous arithmetic and performs no I/O.

`TASTE_KEY` is `clearfeed_taste_v1`. `loadPersonalWeights()` reads the local head. `setTasteVote(handle, post, account, vote)` accepts `fine`, `spam` or null and returns the updated head. For a repeated handle the most recent vote replaces its contribution. Clearing the vote removes the contribution. Up to 64 local votes contribute normalized structural vectors, each scaled by ±0.25. The resulting clean-logit adjustment is capped at ±0.75. Stored taste vectors contain no post text. `sanitizePersonalWeights(value)` reconstructs the head after a storage-change event.

## Settings and receipt integration

Use `DEFAULT_SETTINGS()`, `sanitize(raw)`, `loadSettings()`, `saveSettings(next)` or `updateSettings(mutator)` from `src/shared/settings.ts`. The key is still `settings_v4`. The new defaults enable local AI, high-signal replies and the thread reader. Ragebait and engagement use `collapse`. Finite feed and vanity hiding start off. The feed limit starts at 35 and clamps to an integer from 10 through 200. The default home tab starts at `off`. The other options are `following` and `list`. The list URL starts empty and accepts an HTTPS x.com list permalink.

From `src/shared/receipt.ts`, call `computeWeeklyReceipt(await loadReceipt(), Date.now())` for `{totals, minutesSaved}`. `RECEIPT_KEY` is `clearfeed_receipt_v1`. Subscribe to local storage changes for live updates. Buckets are keyed by UTC YYYY-MM-DD. Totals contain `slopHidden`, `ragebaitHidden`, `engagementHidden`, `farmsHidden`, `countryHidden`, `finitePauses` and `postsSeen`. Each filtered post counts once per document session. Estimated savings use six seconds per filtered post. The content runtime calls `recordReceipt(counter)` and batches writes through `flushReceipt()`.

In the content script, listen on `window` for `clearfeed:finite-pause`. Event detail supplies `{seen, limit, unlock()}`. Call `unlock()` once to grant 15 additional unique posts. A late-mounted UI can call `getFinitePause()` from `src/content/focus.ts`. High-priority reply articles have `data-cf-priority="high"`.
