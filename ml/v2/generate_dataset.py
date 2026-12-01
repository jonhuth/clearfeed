#!/usr/bin/env python3
"""Assemble and audit the fixed Clearfeed v2 corpus. No network access."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
HEADS = ("phishing_scam", "spam_bot", "ai_slop", "engagement_bait", "ragebait")
SPLITS = ("train", "calibration", "eval", "unlabeled")
V1_NAMES = {"engagement_farm": "engagement_bait"}
URL_IN_TEXT = re.compile(r"\bhttps?://[^\s<>\]\"']+", re.I)
HANDLE = re.compile(r"^[a-z0-9_]{1,15}$", re.I)
MENTION = re.compile(r"(?<!\w)@([a-z0-9_]{1,15})\b", re.I)
PHONE = re.compile(r"(?<!\w)\+?\d(?:[\s.-]?\d){5,}(?!\w)")
EMAIL = re.compile(r"\S+@[^\s@]+\.[A-Za-z]{2,}")
SHARED_HOSTS = ("pages.dev", "vercel.app", "github.io", "blogspot.com", "weebly.com", "bolt.host")
SMS_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"


# This key ignores layout, punctuation and Unicode composition for split auditing.
def identity(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stable_key(value):
    return digest(("clearfeed-v2-corpus\0" + value).encode())


def url_key(raw):
    u = urlsplit(raw.rstrip(".,);!?"))
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("non-web URL in corpus")
    return (u.hostname.lower().strip("."), u.path.rstrip("/") or "/", u.query)


def tenant(raw):
    host, _, _ = url_key(raw)
    parts = host.split(".")
    suffix = ".".join(parts[-2:])
    compound = (
        len(parts) >= 3 and parts[-2] in ("com", "co", "org", "net", "gov") and len(parts[-1]) == 2
    )
    if suffix in SHARED_HOSTS or compound:
        return ".".join(parts[-3:])
    return suffix


def post(text, labels, source, family, **context):
    return {
        "text": text,
        "has_link": bool(URL_IN_TEXT.search(text) or context.get("urls")),
        "is_reply": False,
        "labels": None if labels is None else {head: int(head in labels) for head in HEADS},
        "source": source,
        "family": family,
        **context,
    }


def read_table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def account_metadata(rng):
    # Same ranges for both classes. Account shape should never be enough by itself.
    return {
        "followers": int(2 ** rng.uniform(0, 16) - 1),
        "following": int(2 ** rng.uniform(0, 12) - 1),
        "blue_verified": rng.random() < 0.24,
    }


def frozen_v1(path, split):
    for id_, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        data = json.loads(line)
        label = V1_NAMES.get(data["label"], data.pop("label"))
        source = data.pop("source")
        family = source if source.startswith("programmatic:") else f"provider:{split}:{id_}"
        yield post(
            data.pop("text"),
            [label],
            f"v1:{source}",
            f"v1:{family}",
            v1_row=id_,
            **data,
        )


def url_groups(sources, rng):
    groups = defaultdict(list)
    for raw in sources.joinpath("openphish_feed.txt").read_text().splitlines():
        if raw.strip():
            groups[tenant(raw.strip())].append(raw.strip())
    result = defaultdict(list)
    capacity = {"train": 0.58, "calibration": 0.21, "eval": 0.21}
    for _, urls in sorted(groups.items(), key=lambda pair: (-len(pair[1]), stable_key(pair[0]))):
        split = min(capacity, key=lambda x: len(result[x]) / capacity[x])
        result[split].extend(urls)
    for urls in result.values():
        rng.shuffle(urls)
    return result


PHISH_CAPTIONS = {
    "train": (
        "More info",
        "Here is the page",
        "Check the link",
        "I put it here",
        "Follow the instructions",
        "New portal",
    ),
    "calibration": (
        "This should be it",
        "Use this page",
        "That's the new one",
        "Official link",
        "I saved the link",
        "Next step is here",
    ),
    "eval": (
        "Adding it here",
        "That link works",
        "This is the address",
        "Look here",
        "They moved the page",
        "I got this link today",
    ),
}
CONTEXT_ENDINGS = {
    "train": (
        "I double-checked that.",
        "That was this morning.",
        "That's what I saw too.",
        "I saved the details in my notes.",
    ),
    "calibration": (
        "Nothing else changed.",
        "That was after the second attempt.",
        "The timestamp is from yesterday.",
        "That's the current version.",
    ),
    "eval": (
        "I checked again after lunch.",
        "That was on the second pass.",
        "I made a note of it this time.",
        "Still seeing the same behavior today.",
    ),
}
TECH_TOPICS = {
    "train": (
        "the cache TTL",
        "the input cursor",
        "the checkpoint",
        "the run queue",
        "the directory entry",
        "the fallback handler",
    ),
    "calibration": (
        "the escape parser",
        "the memory map",
        "the metadata fields",
        "the rerender",
        "the upload session",
        "the mount options",
    ),
    "eval": (
        "the lock owner",
        "the feature flag",
        "the render job",
        "the redirected request",
        "the generated schema",
        "the failed write",
    ),
}
TECH_CONTEXTS = {
    "train": (
        "I can reproduce the issue around {topic}. Both profiles use the same build.",
        "The first log entry for {topic} is misleading; check the event that follows it.",
        "Can you paste a trace around {topic}? Mine only captures the end.",
    ),
    "calibration": (
        "I ran the example twice and got a different value for {topic}.",
        "The patch improves {topic} if the fallback is disabled.",
        "Here's the bit I use to check {topic} without rebuilding the rest.",
    ),
    "eval": (
        "I disabled the optimization on {topic} and the divergence went away.",
        "The queue is empty by the time we inspect {topic}. I added logging before that.",
        "In my repro, {topic} only changes after a second refresh.",
    ),
}


def benign_posts(links, split, rng):
    for id_, row in enumerate(links):
        url = row["url"]
        handle = row["handle"].lower()
        body = row["substantive_observation"]
        family = f"benign-link:{tenant(url)}"
        for index, text in enumerate(
            (
                f"{body} {url}",
                f"{body} t.co/clearfeed{id_:02d}{split[0]}",
                f"{body} {CONTEXT_ENDINGS[split][id_ % 4]} {url}",
                f"{url}\n{body}",
                f"{TECH_CONTEXTS[split][id_ % 3].format(topic=TECH_TOPICS[split][id_ % 6])} {url}",
                f"{body} I'll paste a shorter repro once I verify the settings. {url}",
            )
        ):
            yield post(
                text,
                [],
                "curated-benign-link+authored-context",
                family,
                author_handle=handle,
                urls=[url],
                is_reply=index > 1,
                **account_metadata(rng),
            )


def phish_posts(urls, lures, split, rng):
    for index, url in enumerate(urls):
        family = f"openphish:{tenant(url)}"
        caption = PHISH_CAPTIONS[split][index % len(PHISH_CAPTIONS[split])]
        text = f"{caption}: {url}" if index % 5 else url
        yield post(
            text,
            ["phishing_scam"],
            "openphish-url+authored-context",
            family,
            urls=[url],
            is_reply=index % 3 != 0,
            **account_metadata(rng),
        )
        text = lures[index % len(lures)]
        if index % 3 == 0:
            text += f" t.co/linkprobe{index:03d}{split[0]}"
        else:
            text += f" {url}"
        labels = ["phishing_scam", "spam_bot"] if index % 5 == 0 else ["phishing_scam"]
        yield post(
            text,
            labels,
            "openphish-url+authored-context",
            family,
            urls=[url],
            is_reply=True,
            **account_metadata(rng),
        )


def handle_bank(sources, benign):
    collision = {entry["handle"].casefold() for entry in benign}
    handles = {
        name.casefold()
        for name in sources.joinpath("levelsio_usernames.txt").read_text().splitlines()
        if HANDLE.fullmatch(name)
    } - collision
    ordered = sorted(handles, key=stable_key)
    n = len(ordered)
    return {
        "train": ordered[: n * 60 // 100],
        "calibration": ordered[n * 60 // 100 : n * 80 // 100],
        "eval": ordered[n * 80 // 100 :],
    }


def community_posts(handles, spam, split, rng):
    topics = TECH_TOPICS[split]
    endings = CONTEXT_ENDINGS[split]
    # A bare handle is weak evidence. Use only a portion of the snapshot and balance account shape.
    for index, handle in enumerate(handles):
        if index % 2 == 0:
            text = f"{spam[index % len(spam)]} ({topics[index // len(spam) % len(topics)]})"
            if index >= len(spam) * len(topics):
                text += f" {endings[index // (len(spam) * len(topics)) % len(endings)]}"
            family = f"levelsio-promo:{split}:{index % len(spam)}"
            yield post(
                text,
                ["spam_bot"],
                "levelsio-handle+authored-promo",
                family,
                is_reply=True,
                author_handle=handle,
                **account_metadata(rng),
            )
        else:
            # Synthetic handles with the same digit and underscore shapes as the listed sample.
            clean_handle = (
                f"dev_{split[0]}_{index:07d}" if index % 4 == 1 else f"r{split[0]}_{index:04d}"
            )
            text = TECH_CONTEXTS[split][index % 3].format(topic=topics[index // 3 % len(topics)])
            # Authored observations create unique clean controls without introducing a label token.
            text += f" {endings[index // 18 % len(endings)]}"
            family = f"account-shape-control:{split}:{index % 3}"
            yield post(
                text,
                [],
                "authored-builder-handle-control",
                family,
                is_reply=True,
                author_handle=clean_handle,
                **account_metadata(rng),
            )


def scenario_posts(scenarios, split, rng):
    for index, row in enumerate(scenarios):
        kind = row["kind"]
        text = row["text"]
        family = f"scenario:{split}:{index}"
        labels = {
            "phish": ["phishing_scam"],
            "impersonation": ["phishing_scam", "spam_bot"],
            "spam": ["spam_bot"],
            "slop_bait": ["ai_slop", "engagement_bait"],
            "hard_clean": [],
        }[kind]
        # Distinct fictional names per split. Matching is a feature; the identity is incidental.
        identity_name = ("Morgan Circuit", "Nico Phase", "Iris Panel")[SPLITS.index(split)]
        op = f"{split[0]}_op_{index:03d}"
        for variant in range(4 if kind != "spam" else 1):
            caption = text if variant == 0 else f"{text} {CONTEXT_ENDINGS[split][variant - 1]}"
            context = account_metadata(rng)
            if kind == "impersonation":
                context.update(
                    {
                        "op_handle": op,
                        "op_display_name": identity_name,
                        "author_display_name": identity_name,
                        "is_reply": True,
                        "author_handle": f"{op}_case",
                    }
                )
            elif kind == "hard_clean" and index % 2 == 0:
                # Legitimate author, or unrelated person with the same public display name.
                context.update(
                    {
                        "op_handle": op,
                        "op_display_name": identity_name,
                        "author_display_name": identity_name,
                        "is_reply": True,
                        "author_handle": op if index % 4 == 0 else f"{op}_else",
                    }
                )
            else:
                context["is_reply"] = kind != "phish" or variant % 2 == 1
            if context["is_reply"] and variant % 2 == 1:
                context["parent_text"] = TECH_CONTEXTS[split][index % 3].format(
                    topic=TECH_TOPICS[split][index % len(TECH_TOPICS[split])],
                )
            yield post(caption, labels, "authored-v2-scenario", family, **context)


def uci_posts(path):
    archive = path.read_bytes()
    if digest(archive) != SMS_SHA256:
        raise ValueError("unexpected UCI SMS Spam Collection archive checksum")
    with zipfile.ZipFile(io.BytesIO(archive)) as data:
        raw_rows = data.read("SMSSpamCollection").decode("utf-8").splitlines()
    candidates = defaultdict(list)
    for line in raw_rows:
        label, separator, text = line.partition("\t")
        if not separator or label not in ("ham", "spam"):
            continue
        if URL_IN_TEXT.search(text) or re.search(r"\bwww\.", text, re.I) or EMAIL.search(text):
            continue
        text = PHONE.sub("[number]", text).strip()
        if len(text) >= 20:
            candidates[label].append(text)
    # Spam is only used for training; held-out SMS rows are unlabelled ham. The two sources
    # never share an exact normalized message or a coarse normalized SMS template.
    seen = set()
    result = defaultdict(list)
    for label, target, split in (("spam", 330, "train"), ("ham", 650, "unlabeled")):
        for text in sorted(set(candidates[label]), key=stable_key):
            key = identity(re.sub(r"\d+", "#", text))
            template = " ".join(key.split()[:8])
            if template in seen:
                continue
            seen.add(template)
            name = f"uci-sms:{stable_key(template)[:18]}"
            labels = ["spam_bot"] if label == "spam" else None
            result[split].append(post(text, labels, "uci-sms-collection", name))
            if len(result[split]) == target:
                break
    return result


def audit_keys(row):
    text = row["text"]
    urls = set(URL_IN_TEXT.findall(text)) | set(row.get("urls", ()))
    handles = set(MENTION.findall(text)) | {row.get("author_handle", ""), row.get("op_handle", "")}
    return {
        "text": {identity(text)},
        "url": {url_key(url) for url in urls},
        "tenant": {tenant(url) for url in urls if not url_key(url)[0].endswith(".example")},
        "handle": {handle.casefold() for handle in handles if handle},
        "family": {row["family"]},
    }


def disjoint(rows):
    # Keep the locked eval set intact. A conflicting earlier example can be excluded.
    claims = defaultdict(dict)
    audit = defaultdict(Counter)
    for split in ("eval", "calibration", "train", "unlabeled"):
        prior_texts = set()
        unique = []
        for row in rows[split]:
            keys = audit_keys(row)
            for kind, values in keys.items():
                if any(claims[kind].get(value, split) != split for value in values):
                    audit[split][kind] += 1
                    break
            else:
                if keys["text"] <= prior_texts:
                    audit[split]["duplicate_within_split"] += 1
                    continue
                prior_texts.update(keys["text"])
                unique.append(row)
                for kind, values in keys.items():
                    claims[kind].update(dict.fromkeys(values, split))
        rows[split] = unique
    return audit


def split_summary(rows):
    return {
        "rows": len(rows),
        "clean": sum(row["labels"] is not None and not any(row["labels"].values()) for row in rows),
        "multi_label": sum(
            row["labels"] is not None and sum(row["labels"].values()) > 1 for row in rows
        ),
        "heads": {head: sum((row["labels"] or {}).get(head, 0) for row in rows) for head in HEADS},
        "sources": dict(
            sorted(Counter(row["source"].split(":programmatic:")[0] for row in rows).items())
        ),
        "url_identities": len({url for row in rows for url in audit_keys(row)["url"]}),
        "families": len({row["family"] for row in rows}),
    }


def generate(output, v1, sources, sms_archive):
    rng = random.Random(723_409)
    scenarios = read_table(sources / "scenarios.tsv")
    benign = read_table(sources / "benign_links.tsv")
    handles = handle_bank(sources, benign)
    malicious = url_groups(sources, rng)
    sms = uci_posts(sms_archive)
    rows = {split: [] for split in SPLITS}
    for split in SPLITS[:3]:
        local_scenarios = [row for row in scenarios if row["split"] == split]
        lures = [row["text"] for row in local_scenarios if row["kind"] == "phish"]
        spam = [row["text"] for row in local_scenarios if row["kind"] == "spam"]
        links = [row for row in benign if row["split"] == split]
        rows[split].extend(frozen_v1(v1 / f"{split}.jsonl", split))
        rows[split].extend(benign_posts(links, split, rng))
        rows[split].extend(phish_posts(malicious[split], lures, split, rng))
        rows[split].extend(community_posts(handles[split], spam, split, rng))
        rows[split].extend(scenario_posts(local_scenarios, split, rng))
    rows["train"].extend(sms["train"])
    rows["unlabeled"].extend(sms["unlabeled"])
    dropped = disjoint(rows)
    for split in SPLITS:
        rng.shuffle(rows[split])

    source_names = (
        "openphish_feed.txt",
        "levelsio_usernames.txt",
        "levelsio_removed_ids.txt",
        "benign_links.tsv",
        "scenarios.tsv",
    )
    manifest = {
        "heads": HEADS,
        "inputs": {name: digest((sources / name).read_bytes()) for name in source_names},
        "uci_archive_sha256": SMS_SHA256,
        "frozen_v1": {split: digest((v1 / f"{split}.jsonl").read_bytes()) for split in SPLITS[:3]},
        "removed_ids_rows": len(
            set((sources / "levelsio_removed_ids.txt").read_text().splitlines())
        ),
        "overlap_rows_excluded": dropped,
        "splits": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    for split, examples in rows.items():
        payload = "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in examples
        ).encode()
        (output / f"{split}.jsonl").write_bytes(payload)
        manifest["splits"][split] = {**split_summary(examples), "sha256": digest(payload)}
        print(f"{split}: {len(examples)} rows ({manifest['splits'][split]['sha256']})")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "data")
    parser.add_argument("--v1", type=Path, default=HERE.parent / "data")
    parser.add_argument("--sources", type=Path, default=HERE / "sources")
    parser.add_argument(
        "--sms-archive",
        type=Path,
        required=True,
        help="Pinned UCI SMS Spam Collection ZIP archive (build-time input).",
    )
    args = parser.parse_args()
    generate(args.output, args.v1, args.sources, args.sms_archive)
