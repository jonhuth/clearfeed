# Clearfeed Mini-Jev v2 model contract

Clearfeed imports `src/core/modelWeights.json` at build time. It is a byte-for-byte
copy of `ml/v2/artifacts/modelWeights.json`. Inference is synchronous, uses typed
arrays and ordinary JavaScript, and performs no I/O. The extension derives URL
features from post text and X's expanded URL metadata. It never resolves or opens
those destinations for classification.

| JSON field | Value or shape |
| --- | --- |
| `version` | `2` |
| `feature_version` | `"clearfeed-minijev-v2"` |
| `hash_buckets` | `4096` |
| `structural_features` | The 26 feature names in the order below |
| `labels` | `["phishing_scam", "spam_bot", "ai_slop", "engagement_bait", "ragebait"]` |
| `weight_bits` | `7` |
| `layer1` | `{shape: [128, 4122], scale, weights_b64, bias}` |
| `layer2` | `{shape: [5, 128], scale, weights_b64, bias}` |
| `trees` | Two ensembles in phishing, spam order. Each tree is a flat array rooted at index 0. A node is a numeric leaf or `[featureIndex, cutoff, leftIndex, rightIndex]`. |
| `temperatures`, `thresholds` | Five positive temperatures and five cutoffs in `[0, 1]`, both in head order |

Each dense layer stores output-major signed quantized weights. Pack each int8
weight as a 7-bit two's-complement code, least-significant bit first, with zero
padding in the last byte. Decode into int8 values. The layer output is
`scale * dot(weights, input) + bias` with float64 accumulation. Apply ReLU to the
first layer's outputs. Tree columns 0–25 are the float32 structural inputs.
Columns 26–30 are the five pre-residual MLP logits. Nodes branch left when the
value is at most the cutoff. Add each ensemble's leaves to its corresponding
logit and divide each logit by its own temperature before applying sigmoid. A
head triggers when its probability reaches its cutoff. A cutoff of 1 disables it.

## Input features

Normalize CRLF and CR to LF, lowercase per Unicode code point, collapse the
explicit whitespace set in the reference to ASCII spaces, and trim edge spaces.
Extract word tokens matching Unicode letters, marks, numbers, or underscore.
Hash UTF-8 word unigrams (`w:<token>`), bigrams (`w2:<left> <right>`), and
code-point character n-grams of lengths 3–5 (`c:<gram>`) over
`^<canonical text>$`. Use FNV-1a with initialization `2166136261` and multiplier
`16777619`. The low 12 bits select the bucket and bit 31 selects a negative
contribution. Sum collisions, L2-normalize the lexical block, and emit populated
float32 values in ascending index order.

Append these structural columns as float32 values at indices 4096–4121.

1. `log1p_char_len`, `uppercase_ratio`, `exclamation_count`, `question_count`,
   `emoji_count`, `hashtag_count`, `mention_count`, `has_thread_cue`,
   `has_dm_cta`, `has_ai_opener`, `line_break_density`, `is_reply`,
   `has_link`, `log1p_followers`, `follow_ratio`, `blue_verified`
2. `has_shortener_url`, `has_suspicious_host`, `has_phish_lure`,
   `has_crypto_scam_cta`, `has_support_impersonation_lure`, `url_count`,
   `url_path_entropy`, `handle_bot_pattern`, `op_name_impersonation`,
   `parent_echo_ratio`

The host feature detects features such as shared hosting, security terms and
Punycode labels. Entropy is the maximum Shannon entropy across parsed URL paths
and query strings after dropping separators. Expanded destinations replace
visible transfer wrappers where available. The OP feature compares the
normalized display names of different accounts in a reply. Parent echo uses
Jaccard overlap over post and parent word sets. Missing thread or account context
produces zero for the corresponding feature.

`ml/v2/verify_inference.py` is the dependency-free reference. Parity fixtures
pin the exact SHA-256 of the weight bytes, the SHA-256 of ascending little-endian
`uint16` index and float32 value pairs, the five probabilities, the triggered
heads, and the primary decision. Python and TypeScript compare probabilities
at an absolute tolerance below `1e-12`.

## Runtime and settings

`inferLocalModel(post, account?, personalWeights?, now?, context?)` returns
`{label, confidence, accepted, probabilities, heads, triggers}`. A phishing
trigger takes primary precedence. Among other triggers, the highest probability
wins with ties resolved by head order. The primary adapter retains
`engagement_farm` and projects the clean confidence as the product of the five
head complements. This is a compatibility score. Per-head probabilities are
independently calibrated and can sum to more than one.

The `clearfeed_taste_v1` key retains existing 16-feature vote vectors. A new vote
replaces that handle's previous vector, and clearing the vote retracts it. Up to
64 votes contribute to a signed adjustment bounded at ±0.75 on the four
non-phishing logits before temperature scaling. Taste votes store no post text.
Use `sanitizePersonalWeights` after a storage change.

Settings remain under `settings_v4`. Older settings acquire the default
`phishingAction: "hide"` during sanitization. Explicit lists, followed and
trusted accounts, and focal-post visibility retain precedence. Multiple
triggered heads contribute explanations. The decision uses the strongest
configured action with phishing first on a tie. Filter actions on ordinary
thread replies use the existing expandable thread summary.

The weekly receipt under `clearfeed_receipt_v1` adds `phishingHidden`. It counts
the category that supplied the actual hide, collapse, or fold once per post and
includes the count in the copied summary and estimated time saved.
