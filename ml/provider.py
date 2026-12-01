"""Generate synthetic X examples with authenticated Grok Build or Antigravity."""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

MODEL = "grok-4.7"
GEMINI_MODEL = "gemini-4-neon-low"
LABELS = ("clean", "ai_slop", "ragebait", "engagement_farm", "spam_bot")
KEY_VARIABLES = {
    "XAI_API_KEY",
    "GROK_API_KEY",
    "XAI_TOKEN",
    "GROK_TOKEN",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_GENAI_USE_VERTEXAI",
}
URL = re.compile(r"https?://|www\.|(?<![\w@])(?:[a-z0-9-]+\.)*example\.com\b", re.IGNORECASE)
GEMINI_SETTINGS = json.dumps(
    {
        "permissions": {
            "deny": [
                "command(*)",
                "read_file(*)",
                "write_file(*)",
                "read_url(*)",
                "execute_url(*)",
                "mcp(*)",
            ]
        }
    }
)

TRAIN_SEEDS = (
    "web releases, backend incidents, gadget repairs, public transport, basketball",
    "football, boxing, indie games, market earnings, film reviews, fan replies",
    "interest rates, food trucks, streaming releases, electrical DIY, climate reports",
    "mobile platform debates, browser standards, baseball, options chatter, local elections",
    "Linux hobbyists, housing policy, cricket, regional banking, music festivals",
    "F1 races, chip supply, open source pull requests, retail pricing, photography",
    "woodturning, archival radio repair, wheelchair rugby practice, trail-race aid stations",
    "local boxing gyms, neighborhood bridge repairs, independent comics printing, saltwater fishing",
    "fridge maintenance, youth baseball practice, elder-care logistics, community meteorology",
    "open street events, rental apartment soundproofing, rowing shells, language translation help",
    "gardening clubs, puzzle tournaments, instrument intonation, maker-space accessibility",
)
EVAL_SEEDS = (
    "cargo-bike maintenance, left-handed guitar, municipal libraries, rugby officiating",
    "volcanology, water district hearings, chess tiebreaks, film subtitles, sewing",
    "contemporary dance, urban tree planting, veterinarian journals, space telemetry",
    "tide-pool survey logs, foster rabbit care, touring theater rigging, curling leagues, steam radiators",
    "orchard pruning, badminton doubles, public wayfinding signs, stained-glass repairs",
    "canal locks, avalanche education, community choirs, replacing laptop hinges",
)
CALIBRATION_SEEDS = (
    "seaside bus timetables, backyard stargazing, museum audio guides, rowing, breadmaking",
    "transit ticketing, national parks, headphone repair, language learning, figure skating",
)


def prompt_for(seed, per_label, split, batch):
    return f"""Write {per_label * len(LABELS)} original synthetic X.com posts for a five-class classifier.
Themes for this batch: {seed}. Variation identifier: {split}-{batch}.
Return ONLY a JSON array. Each object has three keys: text, label, is_reply (JSON boolean).
Produce exactly {per_label} rows in each class. Interleave post and reply formats across
classes. Most examples under 230 characters, some length under 12 or over 250 characters.
Do not reuse wording, account handles or sentence structures within or across labels.
Use authentic capitalization, line breaks, misspellings, sports jargon, numerals, accents,
emojis, Unicode punctuation, and global voices across classes. Use reserved example.com
domains anywhere a link is needed and synthetic handles. Do not collect real posts or use tools.

Labels:
- clean: authentic human including technical deep dives, evidence-backed criticism with
  strong language, friendly short replies, genuine direct questions, international posters,
  opinionated quote reactions, real limited offers, thoughtful numbered threads, metrics,
  em dashes, emoji, and precise or impassioned disagreement. Include at least one complete,
  content-bearing numbered thread, one reasoned expressive complaint, and one ordinary
  person-to-person DM ask where the individual reason for the request is obvious.
- ai_slop: machine-like restatement or empty praise with no concrete added information,
  indistinct productivity wisdom, exaggerated agreement or sterile summaries. Many should
  lack stock AI phrases, em dashes or generic "great post" openers.
- ragebait: designed to set audiences against each other, provoke quote-dunks, shame an
  ordinary preference into an identity test, or grossly overstate a contrived controversy.
  Include subtler bait without explicit insults.
- engagement_farm: bait for replies, shares, saves or follows, manufactured suspense or a
  questionable promise of value contingent on an interaction. Include subtle payoff styles.
- spam_bot: commodity promotion or repetitive unsolicited fan-out copy, including political
  campaign copy-paste, coin or airdrop shills, broker/funnel replies, casino referral messages.
  Include link-free spam and plausible spam mimicking an ordinary reply.

Assign the label based on patterns visible in text alone. Avoid examples requiring guesses
about private intent. Include realistic near-boundary cases and analogous clean examples
using evocative phrasing but clearly motivated by the subject. Short acknowledgments like
"100% agree" are clean. An ordinary standalone product announcement or offer without visible
deception is clean. Promotional spam should show an unsolicited interruption, suspicious
urgency or a low-quality funnel rather than ordinary sales language. Do not describe your process."""


def clean_prompt_for(seed, count, split, batch):
    return f"""Write {count} synthetic X posts, all labeled clean. Use these themes: {seed}.
Variation identifier: {split}-clean-{batch}. Return only a JSON array of objects with text,
label ("clean"), and is_reply (boolean). Use a mix of posts and replies. Invent handle names
and use example.com for any link. Do not collect actual posts or use tools.

Each should read as an authentic human, including hard negatives that superficially resemble
junk. Mix casual, lowercase, and technically precise registers. About one quarter should be
short spontaneous replies under 12 words, with local references or useful concrete detail.
Include these styles in roughly equal proportion with varied tone:
- Strong, angry criticism, dunk-like quote reactions or emotional disagreement with specific
  evidence and context. Criticize decisions or behavior without fabricating an outrage hook.
- Clearly human personal reactions using em dashes, abrupt praise or momentarily polished
  language, as well as very short acknowledgments and international voices.
- Thoughtful numbered threads with substantive content already displayed, ordinary calls to
  action, spontaneous plans, and useful technical links. Never require interacting for a payoff.
- Legitimate sale and fundraising announcements, honest account-appropriate recommendations,
  real link-sharing in a reply, and organic requests to DM about a particular real situation.

Vary punctuation, emojis, hashtags, sentence structure, capitalization and length. Match
topic-specific vocabulary and genuine concerns. Punctuation by itself is not evidence of
automation. Use at most one generic short acknowledgment without any topic-specific text."""


def ask_model(prompt, directory, timeout, provider):
    env = {key: value for key, value in os.environ.items() if key not in KEY_VARIABLES}
    if provider == "gemini":
        command = [
            "agy",
            "--model",
            GEMINI_MODEL,
            "--disable-slash-commands",
            "--settings",
            GEMINI_SETTINGS,
            "--output-format",
            "text",
            "--print-timeout",
            f"{timeout}s",
            "-p",
            prompt,
        ]
    else:
        command = [
            "grok",
            "--model",
            MODEL,
            "--no-memory",
            "--no-subagents",
            "--disable-web-search",
            "--tools",
            "",
            "--max-turns",
            "1",
            "--reasoning-effort",
            "low",
            "--deny",
            "Bash",
            "--deny",
            "Edit",
            "--deny",
            "Read",
            "--deny",
            "Grep",
            "--deny",
            "MCPTool",
            "--deny",
            "WebFetch",
            "--deny",
            "WebSearch",
            "--permission-mode",
            "plan",
            "--output-format",
            "plain",
            "--verbatim",
            "--single",
            prompt,
        ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=directory,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{provider} CLI did not finish within {timeout}s") from None
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{provider} CLI exited with status {error.returncode}") from None
    reply = result.stdout.strip()
    if reply.startswith("```") and reply.endswith("```"):
        reply = reply.partition("\n")[2].rsplit("```", 1)[0].strip()
    decoded = json.loads(reply)
    if not isinstance(decoded, list):
        raise ValueError(f"{provider} must return an array")
    return decoded


def normalize(text):
    return " ".join(text.casefold().split())


def add_metadata(row, split, provider):
    text = row["text"].strip()
    if not text or len(text) > 1200 or "\x00" in text:
        raise ValueError("Expected nonempty X-sized text")
    if row.get("label") not in LABELS or type(row.get("is_reply")) is not bool:
        raise ValueError("Expected a known label and boolean is_reply")

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    # Metadata follows the same distribution for all labels in these batches.
    return {
        "text": text,
        "label": row["label"],
        "is_reply": row["is_reply"],
        "has_link": bool(URL.search(text)),
        "account_age_days": rng.randint(10, 6000),
        "followers": int(10 ** rng.uniform(0, 4.7)),
        "following": int(10 ** rng.uniform(0, 3.5)),
        "blue_verified": rng.random() < 0.15,
        "source": GEMINI_MODEL if provider == "gemini" else MODEL,
        "split": split,
    }


def verify_batches(rows, directory, timeout, verifier):
    prompt = """Classify these synthetic X posts independently. Use only the visible content,
without inferring motives from punctuation or account identity. Allowed classes:
clean (ordinary human post, including intense or promotional opinions that have concrete
substance), ai_slop (empty manufactured praise or restatement), ragebait (contrived anger or
identity shaming to provoke a reaction), engagement_farm (visible bait for interaction), and
spam_bot (unsolicited, repetitive promotion or funnel copy). Return only a JSON array of the
class strings in input order. Do not use tools.\n"""
    sample = [row["text"] for row in rows]
    labels = ask_model(
        prompt + json.dumps(sample, ensure_ascii=False), directory, timeout, verifier
    )
    if len(labels) != len(rows) or any(label not in LABELS for label in labels):
        raise ValueError("Verification response must label every item")
    return Counter((row["label"], label) for label, row in zip(labels, rows, strict=True))


def report_agreement(rows, directory, args):
    if not rows:
        raise ValueError(f"No rows in {args.split}")
    sample = random.Random(args.start_batch).sample(rows, min(len(rows), args.verify_sample))
    counts = verify_batches(sample, directory, args.timeout, args.verifier)
    agreements = sum(count for (expected, result), count in counts.items() if expected == result)
    disagreements = {
        f"{expected} → {result}": count
        for (expected, result), count in sorted(counts.items())
        if expected != result
    }
    name = GEMINI_MODEL if args.verifier == "gemini" else MODEL
    print(
        f"{args.split}: {name} agreement {agreements}/{len(sample)}, "
        f"disagreements={json.dumps(disagreements, ensure_ascii=False)}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("provider_rows.jsonl"))
    parser.add_argument("--split", choices=("train", "calibration", "eval"), default="train")
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--start-batch", type=int, default=0)
    parser.add_argument("--per-label", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--verify-sample", type=int, default=0)
    parser.add_argument("--generator", choices=("grok", "gemini"), default="gemini")
    parser.add_argument("--verifier", choices=("grok", "gemini"), default="grok")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--clean-only", action="store_true", help="Generate only clean hard negatives"
    )
    args = parser.parse_args()
    seeds = {
        "train": TRAIN_SEEDS,
        "calibration": CALIBRATION_SEEDS,
        "eval": EVAL_SEEDS,
    }[args.split]
    if not 0 <= args.start_batch < args.start_batch + args.batches <= len(seeds):
        parser.error(f"Requested batches must fit {len(seeds)} available theme groups")
    max_per_label = 60 if args.clean_only else 16
    if not 1 <= args.per_label <= max_per_label:
        parser.error(f"--per-label must be in 1..{max_per_label}")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.verify_sample < 0 or (args.verify_only and not args.verify_sample):
        parser.error("--verify-only requires a positive --verify-sample")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing = (
        [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines() if line]
        if args.output.exists()
        else []
    )
    seen = {normalize(row["text"]) for row in existing}
    with tempfile.TemporaryDirectory(prefix="clearfeed-provider-") as directory:
        if args.verify_only:
            report_agreement(
                [row for row in existing if row.get("split", "train") == args.split],
                directory,
                args,
            )
            return
        for batch in range(args.start_batch, args.start_batch + args.batches):
            build_prompt = clean_prompt_for if args.clean_only else prompt_for
            labels = ("clean",) if args.clean_only else LABELS
            prompt = build_prompt(seeds[batch], args.per_label, args.split, batch)
            generated = ask_model(prompt, directory, args.timeout, args.generator)
            rows = [add_metadata(row, args.split, args.generator) for row in generated]
            counts = Counter(row["label"] for row in rows)
            if any(counts[label] < args.per_label for label in labels):
                raise ValueError(f"Incomplete or imbalanced provider batch: {dict(counts)}")
            grouped = [[row for row in rows if row["label"] == label] for label in labels]
            rng = random.Random(batch)
            rows = [row for group in grouped for row in rng.sample(group, args.per_label)]
            current = {normalize(row["text"]) for row in rows}
            if len(current) != len(rows) or current & seen:
                raise ValueError("Duplicate synthetic provider post")
            seen.update(current)
            with args.output.open("a", encoding="utf-8") as handle:
                handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            print(f"{args.split} batch {batch}: saved {len(rows)} posts", flush=True)
            if args.verify_sample:
                report_agreement(rows, directory, args)


if __name__ == "__main__":
    main()
