"""Dependency-free reference for the exported Clearfeed student."""

import argparse
import base64
import hashlib
import json
import math
import re
import struct
import unicodedata
from pathlib import Path

LABELS = ("clean", "ai_slop", "ragebait", "engagement_farm", "spam_bot")
BUCKETS = 2048
STRUCTURAL = (
    "log1p_char_len",
    "uppercase_ratio",
    "exclamation_count",
    "question_count",
    "emoji_count",
    "hashtag_count",
    "mention_count",
    "has_thread_cue",
    "has_dm_cta",
    "has_ai_opener",
    "line_break_density",
    "is_reply",
    "has_link",
    "log1p_followers",
    "follow_ratio",
    "blue_verified",
)
WIDTH = BUCKETS + len(STRUCTURAL)
HIDDEN = 64
FEATURE_VERSION = "clearfeed-fnv1a-utf8-v1"
# Explicit whitespace set shared with the TypeScript port.
SPACE = re.compile(
    r"[\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+"
)
THREAD = re.compile(r"🧵|(?:^|[^a-z0-9_])(?:thread|1/\d+)(?:$|[^a-z0-9_])", re.ASCII)
DM_CTA = re.compile(
    r"\b(?:dms? (?:me|open|for)|(?:i(?:'ll| will)|we(?:'ll| will)) dm|(?:comment|reply|drop|type) [^\n]{0,55}(?:dm|inbox))\b",
    re.ASCII,
)
AI_OPENER = re.compile(
    r"^(?:great (?:post|insight|point|perspective|question)|this resonates|it(?:'s| is) (?:truly |absolutely )?fascinating|indeed|well said|absolutely)(?:$|[^a-z0-9_])",
    re.ASCII,
)
HASHTAG = re.compile(r"#[a-z0-9_]", re.ASCII)
MENTION = re.compile(r"@[a-z0-9_]", re.ASCII)


def fnv1a(text):
    value = 2166136261
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def words(text):
    token = []
    for char in text:
        if char == "_" or unicodedata.category(char)[0] in "LMN":
            token.append(char)
        elif token:
            yield "".join(token)
            token.clear()
    if token:
        yield "".join(token)


def emoji_count(text):
    # Count pictographic bases, with flags treated as one pair. ZWJ sequences
    # count each pictographic base. Modifiers and variation selectors add zero.
    bases = regional = 0
    for char in text:
        code = ord(char)
        if 0x1F1E6 <= code <= 0x1F1FF:
            regional += 1
        else:
            bases += (regional + 1) // 2
            regional = 0
            bases += 0x2600 <= code <= 0x27BF or (
                0x1F300 <= code <= 0x1FAFF and not 0x1F3FB <= code <= 0x1F3FF
            )
    return bases + (regional + 1) // 2


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def features(row):
    text = row["text"].replace("\r\n", "\n").replace("\r", "\n")
    # Per-code-point lowercase avoids the contextual final sigma rule.
    lower = "".join(char.lower() for char in text)
    canonical = SPACE.sub(" ", lower).strip(" ")
    tokens = list(words(canonical))
    counts = {}

    def add(token):
        hashed = fnv1a(token)
        bucket = hashed & (BUCKETS - 1)
        counts[bucket] = counts.get(bucket, 0) + (-1 if hashed & 0x80000000 else 1)

    for token in tokens:
        add("w:" + token)
    for left, right in zip(tokens, tokens[1:], strict=False):
        add("w2:" + left + " " + right)
    padded = "^" + canonical + "$"
    for width in (3, 4, 5):
        for start in range(len(padded) - width + 1):
            add("c:" + padded[start : start + width])

    norm = math.sqrt(sum(value * value for value in counts.values())) or 1
    sparse = [(index, float32(counts[index] / norm)) for index in sorted(counts) if counts[index]]
    followers = max(0, row.get("followers", 0))
    following = max(0, row.get("following", 0))
    letters = sum(unicodedata.category(char).startswith("L") for char in text)
    explicit = (
        math.log1p(len(text)),
        sum(unicodedata.category(char) == "Lu" for char in text) / max(1, letters),
        text.count("!"),
        text.count("?"),
        emoji_count(text),
        len(HASHTAG.findall(lower)),
        len(MENTION.findall(lower)),
        bool(THREAD.search(lower)),
        bool(DM_CTA.search(lower)),
        bool(AI_OPENER.search(canonical)),
        text.count("\n") / max(1, len(text)),
        bool(row.get("is_reply")),
        bool(row.get("has_link")),
        math.log1p(followers),
        following / max(1, followers + following),
        bool(row.get("blue_verified")),
    )
    sparse.extend((BUCKETS + i, float32(value)) for i, value in enumerate(explicit) if value)
    return sparse


def unpack_layer(layer, rows, cols):
    data = base64.b64decode(layer["weights_b64"], validate=True)
    if layer["shape"] != [rows, cols] or len(data) != rows * cols or len(layer["bias"]) != rows:
        raise ValueError("Incorrect layer dimensions")
    scale = layer["scale"]
    if not math.isfinite(scale) or scale <= 0 or not all(map(math.isfinite, layer["bias"])):
        raise ValueError("Invalid quantization parameters")
    quantized = struct.unpack(f"{rows * cols}b", data)
    return (
        [tuple(quantized[i : i + cols]) for i in range(0, len(quantized), cols)],
        scale,
        layer["bias"],
    )


def softmax(logits):
    maximum = max(logits)
    exps = [math.exp(value - maximum) for value in logits]
    total = 0.0
    for value in exps:
        total += value
    return [value / total for value in exps]


def classify(probabilities, thresholds):
    # Junk classes compete by raw probability after clearing their own cutoffs.
    winner = 0
    for index in range(1, len(LABELS)):
        if (
            thresholds[index] < 1
            and probabilities[index] >= thresholds[index]
            and (winner == 0 or probabilities[index] > probabilities[winner])
        ):
            winner = index
    return winner


class ReferenceModel:
    def __init__(self, weights):
        if (
            weights["version"] != 1
            or weights["feature_version"] != FEATURE_VERSION
            or weights["hash_buckets"] != BUCKETS
            or tuple(weights["structural_features"]) != STRUCTURAL
            or tuple(weights["labels"]) != LABELS
        ):
            raise ValueError("Mismatched model or feature contract")
        self.layer1 = unpack_layer(weights["layer1"], HIDDEN, WIDTH)
        self.layer2 = unpack_layer(weights["layer2"], len(LABELS), HIDDEN)
        self.thresholds = weights["thresholds"]
        if (
            len(self.thresholds) != len(LABELS)
            or self.thresholds[0] is not None
            or any(not 0 <= value <= 1 for value in self.thresholds[1:])
        ):
            raise ValueError("Invalid thresholds")

    def probabilities(self, sparse):
        weights, scale, bias = self.layer1
        hidden = []
        for row, offset in zip(weights, bias, strict=True):
            accumulator = 0.0
            for index, value in sparse:
                accumulator += value * row[index]
            hidden.append(max(0.0, accumulator * scale + offset))
        weights, scale, bias = self.layer2
        logits = []
        for row, offset in zip(weights, bias, strict=True):
            accumulator = 0.0
            for value, weight in zip(hidden, row, strict=True):
                accumulator += value * weight
            logits.append(accumulator * scale + offset)
        return softmax(logits)

    def predict(self, row):
        return classify(self.probabilities(features(row)), self.thresholds)


def feature_fingerprint(sparse):
    """Little-endian uint16 bucket and float32 value pairs in ascending order."""
    return hashlib.sha256(
        b"".join(struct.pack("<Hf", index, value) for index, value in sparse)
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path(__file__).parent / "artifacts/modelWeights.json"
    )
    parser.add_argument(
        "--fixtures", type=Path, default=Path(__file__).parent / "artifacts/inferenceFixtures.json"
    )
    args = parser.parse_args()
    data = args.weights.read_bytes()
    model = ReferenceModel(json.loads(data))
    fixture = json.loads(args.fixtures.read_text())
    assert hashlib.sha256(data).hexdigest() == fixture["weights_sha256"], "Unexpected weight bytes"
    assert fnv1a("hello") == 0x4F9F2CAB, "FNV-1a mismatch"
    for case in fixture["cases"]:
        sparse = features(case["row"])
        probabilities = model.probabilities(sparse)
        assert feature_fingerprint(sparse) == case["features_sha256"], case["row"]
        assert all(
            abs(a - b) < 1e-12 for a, b in zip(probabilities, case["probabilities"], strict=True)
        ), case["row"]
        assert LABELS[classify(probabilities, model.thresholds)] == case["prediction"], case["row"]
    print(f"Verified SHA-256 and {len(fixture['cases'])} inference fixtures")


if __name__ == "__main__":
    main()
