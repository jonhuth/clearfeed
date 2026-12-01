"""Dependency-free reference for the exported Clearfeed Mini-Jev v2 student."""

import argparse
import base64
import hashlib
import json
import math
import re
import struct
import unicodedata
from pathlib import Path

HEADS = ("phishing_scam", "spam_bot", "ai_slop", "engagement_bait", "ragebait")
BUCKETS = 4096
STRUCTURAL_FEATURES = (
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
    "has_shortener_url",
    "has_suspicious_host",
    "has_phish_lure",
    "has_crypto_scam_cta",
    "has_support_impersonation_lure",
    "url_count",
    "url_path_entropy",
    "handle_bot_pattern",
    "op_name_impersonation",
    "parent_echo_ratio",
)
WIDTH = BUCKETS + len(STRUCTURAL_FEATURES)
HIDDEN = 128
FEATURE_VERSION = "clearfeed-minijev-v2"
TASTE_SCALE = (5, 1, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 8, 1, 1)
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
LINK = re.compile(r"\b(?:https?://[^\s<>\"']+|t\.co/[^\s<>\"']+)", re.ASCII | re.IGNORECASE)
URL_PARTS = re.compile(r"^(?:https?://)?([^/?#\s]+)([^\s]*)$", re.ASCII | re.IGNORECASE)
SHORTENERS = frozenset(
    [
        "t.co",
        "bit.ly",
        "tinyurl.com",
        "cutt.ly",
        "rb.gy",
        "is.gd",
        "rebrand.ly",
        "shorturl.at",
        "ow.ly",
        "buff.ly",
        "lnkd.in",
        "bitly.com",
        "t.ly",
        "goo.gl",
    ]
)
FREE_HOSTS = tuple(
    [
        "pages.dev",
        "workers.dev",
        "vercel.app",
        "netlify.app",
        "web.app",
        "firebaseapp.com",
        "github.io",
        "wixsite.com",
        "weebly.com",
        "blogspot.com",
        "carrd.co",
        "duckdns.org",
        "glitch.me",
        "ngrok-free.app",
        "sites.google.com",
        "cloudfront.net",
    ]
)
HOST_CUE = re.compile(
    r"(?:^|[.-])(?:secure|verify|verification|login|auth|wallet|claim|airdrop|restore|recover|recovery|support|reward|bonus|connect|signin|update)(?:$|[.-])",
    re.ASCII,
)
IP_HOST = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$", re.ASCII)
DOCUMENTATION_IP = ("192.0.2.", "198.51.100.", "203.0.113.")
PHISH_LURE = re.compile(
    r"\b(?:(?:claim|redeem|activate) (?:your |the )?(?:airdrop|bonus|reward|allocation|refund|tokens?|now)|(?:verify|validate|revalidate|restore|unlock|secure|suspend|reactivate|sync|rectify) (?:your |the )?(?:identity|profile|account|wallet|access|payment)|(?:confirm|update) (?:your |the )?(?:billing|payment|login|password|credentials)|(?:sign|log) in to (?:continue|verify|claim)|(?:account|wallet) (?:has been |was |is |will be )?(?:locked|suspended|limited|flagged|restricted))\b",
    re.ASCII,
)
PHISH_FLOW = re.compile(
    r"\b(?:(?:unlock|restore|reactivate|resync|revalidate|validate|verify|confirm) (?:your |the )?(?:wallet signature|account status|login session|payment method|access)|(?:reactivate|restore) (?:before|to continue)|(?:authenticate|verify|validate) (?:again |now )?(?:at|via|through|using)|(?:sign in|log in|enter) (?:using|via|through) (?:your |the |our )?(?:secure|verification|resolution|recovery) (?:form|page|portal|link)|(?:wallets?|assets?) [^.\n]{0,35}(?:must|need to) (?:link|migrate|reconnect))\b",
    re.ASCII,
)
CRYPTO_CTA = re.compile(
    r"\b(?:connect (?:your |the )?wallet|sign (?:the |a |this )?transaction|(?:approve|revoke) (?:your |the )?(?:wallet|token|permission)|seed phrase|recovery phrase|private key|(?:claim|redeem) (?:your |the )?(?:airdrop|allocation|tokens?)|airdrop (?:is live|ends|eligibility)|(?:wallet|crypto) (?:validation|rectification))\b",
    re.ASCII,
)
CRYPTO_FLOW = re.compile(
    r"\b(?:(?:import|link|pair|reconnect|resync|migrate) (?:your |the )?(?:wallet|address|assets)|(?:enter|paste|provide|send|share) (?:your |the )?(?:12 words|24 words|twelve words|recovery code|wallet key)|(?:confirm|authorize|sign) (?:your |the |this )?(?:wallet signature|spend approval|migration|permit)|(?:lock|unlock|claim) (?:your |the )?(?:token balance|wallet balance|allocation|distribution)|wallet (?:sync|migration|signature|revalidation) (?:issue|failed|required|link))\b",
    re.ASCII,
)
SUPPORT_LURE = re.compile(
    r"\b(?:(?:dm|message|contact|inbox|reach out to) (?:me|us|our (?:team|agent)|support|@\w+)|(?:official|customer|live|wallet|technical) support|(?:support|recovery) (?:desk|team|agent|specialist|service|ticket)|(?:recover|restore) (?:your |lost )?(?:funds|crypto|wallet|account)|(?:send|share) (?:your |the )?(?:seed|phrase|otp|ticket|case id))\b",
    re.ASCII,
)
SUPPORT_FLOW = re.compile(
    r"\b(?:(?:my|our) (?:only |official )?(?:backup|helpdesk|help desk) (?:account|profile|handle)|(?:my|our) official backup|(?:verification|recovery|resolution) (?:portal|form)|(?:get|send) (?:your |the )?(?:funds|crypto) back|(?:immediate|urgent) (?:account|wallet) (?:recovery|help)|(?:account|wallet) recovery (?:team|agent|specialist|desk|ticket|link|portal)|contact me from this account)\b",
    re.ASCII,
)
BOT_HANDLE = re.compile(
    r"(?:\d{4,}$|(?:^|_)\w{1,6}_\d{2,}$|(?:^|_)(?:reply|promo|airdrops?|giveaways?|earn|crypto)_?\d*$|(?:bot|promo|airdrop|rewards?)\d{2,}$|(?:^|_)(?:ai|bot|auto|agent|shill|pump|signals?)(?:_|$))",
    re.ASCII | re.IGNORECASE,
)


def parse_urls(text, expanded):
    candidates = [(value, True) for value in expanded]
    candidates.extend((match[0], False) for match in LINK.finditer(text))
    urls = {}
    expanded_count = 0
    for candidate, is_expanded in candidates:
        match = URL_PARTS.fullmatch(candidate.rstrip(".,!?;:)]}"))
        if not match:
            continue
        authority, path = match.groups()
        host = authority.rsplit("@", 1)[-1].split(":", 1)[0].lower().rstrip(".")
        if not is_expanded and host == "t.co" and expanded_count:
            expanded_count -= 1
            continue
        if is_expanded and host != "t.co":
            expanded_count += 1
        if host:
            urls[(host, path)] = None
    return list(urls)


def suspicious_host(host):
    return (
        (IP_HOST.fullmatch(host) is not None and not host.startswith(DOCUMENTATION_IP))
        or any(part.startswith("xn--") for part in host.split("."))
        or any(host == suffix or host.endswith("." + suffix) for suffix in FREE_HOSTS)
        or HOST_CUE.search(host) is not None
        or host.count("-") >= 3
    )


def path_entropy(path):
    chars = [ch for ch in path[:256] if ch not in "/?#&="]
    if not chars:
        return 0
    counts = {}
    for ch in chars:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((count / len(chars)) * math.log2(count / len(chars)) for count in counts.values())


def impersonates_op(row):
    author = (row.get("author_handle") or "").lower().lstrip("@")
    op = (row.get("op_handle") or "").lower().lstrip("@")
    if not row.get("is_reply") or not author or not op or author == op:
        return False
    names = [
        "".join(ch for ch in (row.get(key) or "").lower() if unicodedata.category(ch)[0] in "LN")
        for key in ("author_display_name", "op_display_name")
    ]
    return len(names[0]) >= 3 and names[0] == names[1]


def echo_ratio(text, parent):
    def clean_words(value):
        value = LINK.sub(" ", value)
        value = re.sub(r"(^|\s)@[a-zA-Z0-9_]{1,20}", " ", value)
        return set(words(value.lower()))

    if not parent:
        return 0
    child, parent = clean_words(text), clean_words(parent)
    return len(child & parent) / max(1, len(child | parent))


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


def sparse_features(row, buckets=BUCKETS):
    text = row["text"].replace("\r\n", "\n").replace("\r", "\n")
    # Per-code-point lowercase avoids the contextual final sigma rule.
    lower = "".join(char.lower() for char in text)
    canonical = SPACE.sub(" ", lower).strip(" ")
    tokens = list(words(canonical))
    counts = {}

    def add(token):
        hashed = fnv1a(token)
        bucket = hashed & (buckets - 1)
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
    urls = parse_urls(text, row.get("urls") or [])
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
        bool(row.get("has_link") or urls),
        math.log1p(followers),
        following / max(1, followers + following),
        bool(row.get("blue_verified")),
        any(host in SHORTENERS for host, _ in urls),
        any(suspicious_host(host) for host, _ in urls),
        bool(PHISH_LURE.search(lower) or PHISH_FLOW.search(lower)),
        bool(CRYPTO_CTA.search(lower) or CRYPTO_FLOW.search(lower)),
        bool(SUPPORT_LURE.search(lower) or SUPPORT_FLOW.search(lower)),
        len(urls),
        max((path_entropy(path) for _, path in urls), default=0),
        bool(BOT_HANDLE.search(row.get("author_handle") or "")),
        impersonates_op(row),
        row["parent_echo"]
        if "parent_echo" in row
        else echo_ratio(text, row.get("parent_text") or ""),
    )
    sparse.extend((buckets + i, float32(value)) for i, value in enumerate(explicit) if value)
    return sparse


def unpack_layer(layer, rows, cols):
    size = rows * cols
    data = base64.b64decode(layer["weights_b64"], validate=True)
    if (
        layer["shape"] != [rows, cols]
        or len(data) != (size * 7 + 7) // 8
        or len(layer["bias"]) != rows
    ):
        raise ValueError("Incorrect packed layer dimensions")
    scale = layer["scale"]
    if not math.isfinite(scale) or scale <= 0 or not all(map(math.isfinite, layer["bias"])):
        raise ValueError("Invalid quantization parameters")
    codes, pending, bits = [], 0, 0
    for byte in data:
        pending |= byte << bits
        bits += 8
        while bits >= 7 and len(codes) < size:
            code = pending & 127
            codes.append(code - 128 if code >= 64 else code)
            pending >>= 7
            bits -= 7
    if pending or len(codes) != size:
        raise ValueError("Invalid packed weight padding")
    return [codes[i : i + cols] for i in range(0, size, cols)], scale, layer["bias"]


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1 + exp)


def triggers(probabilities, thresholds):
    return [
        head
        for head, probability, cutoff in zip(HEADS, probabilities, thresholds, strict=True)
        if cutoff < 1 and probability >= cutoff
    ]


def classify(probabilities, thresholds):
    active = triggers(probabilities, thresholds)
    if "phishing_scam" in active:
        return "phishing_scam"
    if not active:
        return "clean"
    winner = max(active, key=lambda head: probabilities[HEADS.index(head)])
    return "engagement_farm" if winner == "engagement_bait" else winner


def tree_value(tree, features):
    index = 0
    while isinstance(node := tree[index], list):
        feature, cutoff, left, right = node
        index = left if features[feature] <= cutoff else right
    return node


class ReferenceModel:
    def __init__(self, weights):
        if (
            weights["version"] != 2
            or weights["weight_bits"] != 7
            or weights["feature_version"] != FEATURE_VERSION
            or weights["hash_buckets"] != BUCKETS
            or tuple(weights["structural_features"]) != STRUCTURAL_FEATURES
            or tuple(weights["labels"]) != HEADS
        ):
            raise ValueError("Mismatched model or feature contract")
        self.layer1 = unpack_layer(weights["layer1"], HIDDEN, WIDTH)
        self.layer2 = unpack_layer(weights["layer2"], len(HEADS), HIDDEN)
        self.trees = weights["trees"]
        self.temperatures = weights["temperatures"]
        self.thresholds = weights["thresholds"]
        if (
            len(self.trees) != 2
            or len(self.thresholds) != len(HEADS)
            or any(not 0 <= value <= 1 for value in self.thresholds)
            or len(self.temperatures) != len(HEADS)
            or any(not math.isfinite(value) or value <= 0 for value in self.temperatures)
        ):
            raise ValueError("Invalid model calibration")

    def logits(self, sparse):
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

        tabular = [0.0] * len(STRUCTURAL_FEATURES)
        for index, value in reversed(sparse):
            if index < BUCKETS:
                break
            tabular[index - BUCKETS] = value
        tabular.extend(logits)
        for head, trees in enumerate(self.trees):
            for tree in trees:
                logits[head] += tree_value(tree, tabular)
        return logits

    def probabilities(self, sparse):
        return [
            sigmoid(value / temperature)
            for value, temperature in zip(self.logits(sparse), self.temperatures, strict=True)
        ]

    def predict(self, row):
        return classify(self.probabilities(sparse_features(row)), self.thresholds)


def feature_fingerprint(sparse):
    """Little-endian uint16 bucket and float32 value pairs in ascending order."""
    return hashlib.sha256(b"".join(struct.pack("<Hf", *entry) for entry in sparse)).hexdigest()


def fixture_rows():
    return [
        {"text": ""},
        {"text": "Great insight! Comment YES and I'll DM the PDF 🧵"},
        {"text": "Thanks, that fixes it!\r\nJe n'avais pas vu le café ☕🇫🇷"},
        {"text": "İSTANBUL ΟΣ — 数据/模型, مكتبة التجارب, 👩🏾‍💻🇯🇵!!!", "is_reply": True},
        {
            "text": "Claim your airdrop now. Connect your wallet and sign this transaction: https://verify-wallet.pages.dev/claim/771"
        },
        {
            "text": "Official support here. DM me your recovery phrase to restore your account.",
            "is_reply": True,
            "author_handle": "ledgerdesk8851",
            "followers": 4,
            "following": 2800,
        },
        {
            "text": "I can help recover your funds. Send your case ID to our support agent.",
            "is_reply": True,
            "author_handle": "maya_help_78",
            "author_display_name": "Maya Chen ✅",
            "op_handle": "maya_chen",
            "op_display_name": "MAYA CHEN",
            "parent_text": "Did anyone else lose funds after the bridge failed?",
        },
        {
            "text": "I updated the trace in the issue.",
            "is_reply": True,
            "author_handle": "maya_chen",
            "author_display_name": "Maya Chen",
            "op_handle": "maya_chen",
            "op_display_name": "Maya Chen",
        },
        {
            "text": "My account got locked after travel. Is there a support agent who can explain the recovery flow?",
            "is_reply": True,
            "author_handle": "kernel_trace1984",
            "followers": 29,
            "following": 67,
        },
        {"text": "Trust nothing they say. Quote this if you're sick of their lies."},
        {
            "text": "Follow my page for guaranteed profits! I keep sending the same deal to everyone. Verify your wallet at https://claim-wallet.example.",
            "is_reply": True,
            "author_handle": "supportdesk82911",
            "followers": 9,
            "following": 4242,
        },
        {
            "text": "Great insight! Check my bio for the best crypto deals 🔥🚀",
            "is_reply": True,
            "author_handle": "promo8192502",
            "followers": 3,
            "following": 4912,
        },
        {
            "text": "I rebased the stack onto LLVM 19 and traced a miscompile to vector widening. Repro: https://github.com/llvm/llvm-project",
            "author_handle": "build_tools1993",
            "followers": 32,
            "following": 720,
        },
        {
            "text": "The tracker links to the patch https://t.co/Fa82x3 and the review https://t.co/kjf928",
            "urls": [
                "https://docs.python.org/3/library/asyncio.html",
                "https://arxiv.org/abs/1706.03762",
            ],
        },
        {
            "text": "Verify your account. https://t.co/abC92",
            "urls": ["https://bit.ly/abc123X"],
            "is_reply": True,
            "author_handle": "promo_r41",
        },
        {
            "text": "Follow-up on the cache race",
            "parent_text": "Follow-up on the state race",
            "is_reply": True,
        },
        {
            "text": "See the HTTPS fields http://203.0.113.42/a?x=𐈁&y=%2f #url",
            "author_handle": "devtrace_2024",
            "parent_echo": 0.625,
        },
        {
            "text": "Porting a network tool: (https://a-b-c-d.example:8443/query). https://xn--bcher-kva.example/euro"
        },
        {
            "text": "I published the CSS examples at https://sindresorhus.github.io and the source at https://github.com/sindresorhus/awesome.",
            "author_handle": "sindresorhus",
            "followers": 58_000,
            "following": 831,
        },
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path(__file__).parent / "artifacts/modelWeights.json"
    )
    parser.add_argument(
        "--fixtures", type=Path, default=Path(__file__).parent / "artifacts/inferenceFixtures.json"
    )
    parser.add_argument("--write-fixtures", action="store_true")
    args = parser.parse_args()
    data = args.weights.read_bytes()
    model = ReferenceModel(json.loads(data))
    digest = hashlib.sha256(data).hexdigest()
    if args.write_fixtures:
        cases = []
        for row in fixture_rows():
            sparse = sparse_features(row)
            probabilities = model.probabilities(sparse)
            cases.append(
                {
                    "row": row,
                    "features_sha256": feature_fingerprint(sparse),
                    "probabilities": probabilities,
                    "triggers": triggers(probabilities, model.thresholds),
                    "prediction": classify(probabilities, model.thresholds),
                }
            )
        args.fixtures.parent.mkdir(parents=True, exist_ok=True)
        args.fixtures.write_text(
            json.dumps({"weights_sha256": digest, "cases": cases}, ensure_ascii=False, indent=2)
            + "\n"
        )
    fixture = json.loads(args.fixtures.read_text())
    assert digest == fixture["weights_sha256"], "Unexpected weight bytes"
    assert fnv1a("hello") == 0x4F9F2CAB, "FNV-1a mismatch"
    assert len(fixture["cases"]) >= 12
    for case in fixture["cases"]:
        sparse = sparse_features(case["row"])
        probabilities = model.probabilities(sparse)
        assert feature_fingerprint(sparse) == case["features_sha256"], case["row"]
        assert all(
            abs(a - b) < 1e-12 for a, b in zip(probabilities, case["probabilities"], strict=True)
        ), case["row"]
        assert triggers(probabilities, model.thresholds) == case["triggers"], case["row"]
        assert classify(probabilities, model.thresholds) == case["prediction"], case["row"]
    print(f"Verified SHA-256 and {len(fixture['cases'])} inference fixtures ({digest})")


if __name__ == "__main__":
    main()
