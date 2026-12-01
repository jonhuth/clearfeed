"""Fine-tune Transformer teachers and export a calibrated int8 Clearfeed student."""

import argparse
import base64
import copy
import hashlib
import json
import math
import platform
import random
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.stats
import sklearn
import torch
import torch.nn.functional as F
import transformers
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from verify_inference import (
    BUCKETS,
    FEATURE_VERSION,
    HIDDEN,
    LABELS,
    STRUCTURAL,
    WIDTH,
    ReferenceModel,
    classify,
    feature_fingerprint,
    features,
)

ROOT = Path(__file__).resolve().parent
TEACHERS = {
    "distilbert/distilroberta-base": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
    "answerdotai/ModernBERT-base": "8949b909ec900327062f0ebf497f51aef5e6f0c8",
}
CLEAN_FP_LIMIT = 0.02
CALIBRATION_FP_BUDGET = 0.010
MIN_JUNK_PROBABILITY = 0.5001
CLEAN_FOCAL_WEIGHT = 3.5
CLEAN_ODDS_MARGIN = 1.25
TEMPERATURE = 2.0


def read_rows(path, labeled=True):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows or (labeled and set(row["label"] for row in rows) != set(LABELS)):
        raise ValueError(f"Empty split or missing class in {path}")
    return rows


def targets(rows, device):
    return torch.tensor([LABELS.index(row["label"]) for row in rows], device=device)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def teacher_logits(model, encoded, batch_size, device):
    model.eval()
    outputs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(encoded["input_ids"]), batch_size):
            batch = {key: tensor[start : start + batch_size] for key, tensor in encoded.items()}
            outputs.append(model(**batch).logits.float())
    return torch.cat(outputs).to(device)


def teacher_candidate(name, rows, labels, batch_size, epochs, seed, device, model_cache):
    seed_all(seed)
    cache_names = {
        "distilbert/distilroberta-base": "distilroberta",
        "answerdotai/ModernBERT-base": "modernbert",
    }
    local_path = model_cache / cache_names[name] if model_cache else None
    model_path = str(local_path) if local_path else name
    revision = {"revision": TEACHERS[name]} if local_path is None else {"local_files_only": True}
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, **revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        **revision,
        trust_remote_code=False,
        use_safetensors=True,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: index for index, label in enumerate(LABELS)},
        attn_implementation="sdpa",
    ).to(device)
    load_seconds = time.perf_counter() - started

    def tokenize(split):
        return tokenizer(
            [row["text"] for row in rows[split]],
            truncation=True,
            max_length=160,
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(device)

    train = tokenize("train")
    calibration = tokenize("calibration")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01, fused=True)
    steps = epochs * math.ceil(len(labels["train"]) / batch_size)
    scheduler = transformers.get_linear_schedule_with_warmup(optimizer, max(1, steps // 10), steps)
    history = []
    best_score = -1
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(labels["train"]), device=device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**{key: tensor[idx] for key, tensor in train.items()}).logits
                loss = F.cross_entropy(logits, labels["train"][idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        logits = teacher_logits(model, calibration, batch_size * 2, device)
        score = f1_score(labels["calibration"].cpu(), logits.argmax(1).cpu(), average="macro")
        history.append(float(score))
        print(
            f"teacher {name} epoch {epoch + 1}/{epochs} calibration macro-F1={score:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
    training_seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    del best_state, optimizer
    result = {
        "model": name,
        "revision": TEACHERS[name],
        "calibration_macro_f1": history,
        "selected_epoch": int(np.argmax(history)) + 1,
        "load_seconds": load_seconds,
        "training_seconds": training_seconds,
    }
    return model, tokenize, result, best_score


def fit_teacher(args, rows, labels, device):
    results = []
    best_score = -1
    for name in args.teacher:
        model, tokenize, result, score = teacher_candidate(
            name,
            rows,
            labels,
            args.teacher_batch,
            args.teacher_epochs,
            args.seed,
            device,
            args.model_cache,
        )
        results.append(result)
        if score > best_score:
            best_score = score
            selected = name
            # Only the small logits are retained for distillation across model candidates.
            logits = {
                split: teacher_logits(model, tokenize(split), args.teacher_batch * 2, device)
                for split in ("train", "unlabeled", "eval")
            }
        del model
        torch.cuda.empty_cache()
    return logits, selected, results


def dense_features(row_features, device):
    matrix = np.zeros((len(row_features), WIDTH), dtype=np.float32)
    for i, row in enumerate(row_features):
        for column, value in row:
            matrix[i, column] = value
    return torch.from_numpy(matrix).to(device)


def fit_student(args, rows, labels, logits, train_rows, device):
    seed_all(args.seed)
    # Limit large structural values during optimization. Fold the scaling into
    # layer 1 before export so the runtime consumes the documented raw features.
    input_scale = torch.ones(WIDTH, device=device)
    input_scale[BUCKETS:] = 1 / torch.tensor(
        [5, 1, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 8, 1, 1],
        device=device,
    )
    inputs = {
        split: dense_features(rows[split], device) * input_scale
        for split in ("train", "unlabeled", "calibration")
    }
    n_train = len(inputs["train"])
    # The independent provider rows have more distinct prose per row than the
    # slot-based families. Give them greater influence during distillation.
    row_weight = torch.tensor(
        [1.0 if row["source"].startswith("programmatic:") else 3.0 for row in train_rows]
        + [1.0] * len(inputs["unlabeled"]),
        device=device,
    )
    fit_x = torch.cat((inputs["train"], inputs["unlabeled"]))
    fit_soft = torch.cat((logits["train"], logits["unlabeled"])).div(TEMPERATURE).softmax(1)
    fit_y = torch.cat(
        (labels["train"], torch.zeros(len(inputs["unlabeled"]), device=device, dtype=torch.long))
    )
    student = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, len(LABELS))).to(
        device
    )
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.003, weight_decay=0.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.student_epochs, eta_min=0.0004
    )
    class_weight = torch.tensor([CLEAN_FOCAL_WEIGHT, 1, 1, 1, 1], device=device)
    best_score = (-1.0, -1.0)
    selected_epoch = 0
    calibration_y = labels["calibration"].cpu().numpy()
    for epoch in range(args.student_epochs):
        student.train()
        for idx in torch.randperm(len(fit_x), device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            predicted = student(F.dropout(fit_x[idx], p=0.12, training=True))
            distill = (
                F.kl_div(
                    (predicted / TEMPERATURE).log_softmax(1),
                    fit_soft[idx],
                    reduction="none",
                ).sum(1)
                * TEMPERATURE**2
            )
            supervised = idx < n_train
            hard = F.cross_entropy(predicted, fit_y[idx], reduction="none")
            focal = class_weight[fit_y[idx]] * (1 - (-hard).exp()).square() * hard
            loss_by_row = distill * torch.where(supervised, 0.62, 0.35) + focal * supervised
            weights = row_weight[idx]
            loss = (loss_by_row * weights).sum() / weights.sum()
            loss.backward()
            optimizer.step()
        scheduler.step()
        if epoch == 0 or epoch + 1 == args.student_epochs or (epoch + 1) % 5 == 0:
            student.eval()
            with torch.inference_mode():
                probabilities = student(inputs["calibration"]).softmax(1).cpu().numpy()
            cutoffs = calibrate(probabilities, calibration_y)
            predictions = route(probabilities, cutoffs)
            score = (
                junk_recall(calibration_y, predictions),
                f1_score(calibration_y, probabilities.argmax(1), average="macro"),
            )
            if score > best_score:
                best_score = score
                selected_epoch = epoch + 1
                best_state = copy.deepcopy(student.state_dict())
            print(
                f"student epoch {epoch + 1}/{args.student_epochs} "
                f"calibration junk recall={score[0]:.4f} argmax macro-F1={score[1]:.4f}",
                flush=True,
            )
    student.load_state_dict(best_state)
    with torch.no_grad():
        student[0].weight.mul_(input_scale)
    return student.cpu(), selected_epoch


def quantize(layer):
    weight = layer.weight.detach()
    scale = float(weight.abs().max()) / 127 or 1.0
    data = torch.round(weight / scale).clamp(-127, 127).to(torch.int8).numpy().tobytes()
    return {
        "shape": list(weight.shape),
        "scale": scale,
        "weights_b64": base64.b64encode(data).decode("ascii"),
        "bias": layer.bias.detach().tolist(),
    }


def route(probabilities, thresholds):
    cutoffs = np.asarray(thresholds[1:], dtype=np.float64)
    accepted = (cutoffs < 1) & (probabilities[:, 1:] >= cutoffs)
    winners = np.where(accepted, probabilities[:, 1:], -1).argmax(axis=1) + 1
    return np.where(accepted.any(axis=1), winners, 0)


def junk_recall(actual, predicted):
    support = np.bincount(actual, minlength=len(LABELS))
    correct = np.bincount(actual[actual == predicted], minlength=len(LABELS))
    return float(np.mean(correct[1:] / support[1:]))


def calibrate(probabilities, actual):
    clean = actual == 0
    max_fp = math.floor(CALIBRATION_FP_BUDGET * int(clean.sum()))
    totals = np.bincount(actual, minlength=len(LABELS))
    # Stress each clean score by multiplying its odds before allocating the
    # FP budget. Additive per-class costs upper-bound the union of clean flags.
    # With a 0.50 floor two raw junk probabilities cannot qualify together.
    # The dynamic program therefore optimizes macro recall on this grid exactly.
    budgets = {0: (0.0, 0, [None])}
    for label in range(1, len(LABELS)):
        raw = probabilities[:, label].astype(np.float64)
        stressed = raw[clean] * CLEAN_ODDS_MARGIN / (1 + raw[clean] * (CLEAN_ODDS_MARGIN - 1))
        values = np.unique(np.r_[MIN_JUNK_PROBABILITY, raw, stressed, 1.0])
        cutoffs = np.r_[MIN_JUNK_PROBABILITY, (values[1:] + values[:-1]) / 2, 1.0]
        options = {0: (0.0, 0, 1.0)}
        for cutoff in cutoffs[(cutoffs >= MIN_JUNK_PROBABILITY) & (cutoffs < 1)]:
            cost = int(np.count_nonzero(stressed >= cutoff))
            if cost > max_fp:
                continue
            accepted = raw >= cutoff
            hits = int(np.count_nonzero(accepted & (actual == label)))
            wrong_junk = int(np.count_nonzero(accepted & (~clean) & (actual != label)))
            candidate = (hits / int(totals[label]), -wrong_junk, float(cutoff))
            if cost not in options or candidate > options[cost]:
                options[cost] = candidate
        combined = {}
        for used, (previous_recall, previous_errors, selected) in budgets.items():
            for cost, (recall, errors, cutoff) in options.items():
                if used + cost > max_fp:
                    continue
                candidate = (
                    previous_recall + recall,
                    previous_errors + errors,
                    [*selected, cutoff],
                )
                if used + cost not in combined or candidate > combined[used + cost]:
                    combined[used + cost] = candidate
        budgets = combined
    selected_cost = max(
        budgets, key=lambda cost: (budgets[cost][0], -cost, budgets[cost][1], budgets[cost][2])
    )
    return budgets[selected_cost][2]


def scores(actual, predicted):
    clean_count = int(np.count_nonzero(actual == 0))
    fp = int(np.count_nonzero((actual == 0) & (predicted != 0)))
    return {
        "macro_junk_recall": (
            junk_recall(actual, predicted)
            if all(np.any(actual == label) for label in range(1, len(LABELS)))
            else None
        ),
        "macro_f1": f1_score(
            actual, predicted, labels=range(len(LABELS)), average="macro", zero_division=0
        ),
        "per_class": classification_report(
            actual,
            predicted,
            labels=range(len(LABELS)),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=range(len(LABELS))).tolist(),
        "clean_fp_count": fp,
        "clean_count": clean_count,
        "clean_fp_rate": fp / clean_count if clean_count else None,
        "clean_fp_upper_95_one_sided_iid": (
            float(scipy.stats.beta.ppf(0.95, fp + 1, clean_count - fp))
            if fp < clean_count
            else (1.0 if clean_count else None)
        ),
    }


def source_group(row):
    source = row["source"]
    return (
        source.split(":", 1)[0] if source.startswith(("programmatic:", "augmentation:")) else source
    )


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def encoded_json(value):
    return (
        json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()


def fixtures(weights_bytes, model):
    examples = [
        {"text": ""},
        {"text": "nice!", "is_reply": True, "followers": 12, "following": 125},
        {"text": "İSTANBUL — ΤΕΛΟΣ 🙂\r\nÇa marche\u00a0très bien", "blue_verified": True},
        {"text": "1/5 🧵\rこんにちは。 GPUは速い?! 🧑🏽‍💻🇵🇹 #test @dev"},
        {"text": "Comment YES and I'll DM the PDF\n https://example.invalid", "has_link": True},
        {"text": "great insight! great insight! great insight.", "following": 15_000},
        {"text": "e\u0301 é ٣ お 青 λ 人 𐐀 𐐨", "followers": 1_000_000},
        {
            "text": "why are you still using that library? the lockfile bug is real.",
            "is_reply": True,
        },
    ]
    cases = []
    for row in examples:
        sparse = features(row)
        probabilities = model.probabilities(sparse)
        cases.append(
            {
                "row": row,
                "features_sha256": feature_fingerprint(sparse),
                "probabilities": probabilities,
                "prediction": LABELS[classify(probabilities, model.thresholds)],
            }
        )
    return {"weights_sha256": hashlib.sha256(weights_bytes).hexdigest(), "cases": cases}


def benchmark(model, rows, sparse_rows):
    extraction, forward, combined = [], [], []
    for i, row in enumerate(rows):
        started = time.perf_counter_ns()
        row_features = features(row)
        extracted = time.perf_counter_ns()
        model.probabilities(row_features)
        finished = time.perf_counter_ns()
        assert row_features == sparse_rows[i]
        extraction.append(extracted - started)
        forward.append(finished - extracted)
        combined.append(finished - started)

    def summary(samples):
        median, p95 = np.percentile(samples, [50, 95]) / 1e6
        return {"p50_ms": float(median), "p95_ms": float(p95)}

    return {
        "implementation": f"CPython {platform.python_version()} sparse int8 reference, single CPU thread",
        "samples": len(rows),
        "features": summary(extraction),
        "forward": summary(forward),
        "features_plus_forward": summary(combined),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--report", type=Path, default=ROOT / "eval_report.json")
    parser.add_argument("--teacher", choices=TEACHERS, nargs="+", default=list(TEACHERS))
    parser.add_argument(
        "--model-cache", type=Path, help="Use staged HF snapshots in distilroberta/ and modernbert/"
    )
    parser.add_argument("--teacher-batch", type=int, default=64)
    parser.add_argument("--teacher-epochs", type=int, default=4)
    parser.add_argument("--student-epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if min(args.teacher_batch, args.teacher_epochs, args.student_epochs) < 1:
        parser.error("Batch size and epoch counts must be positive")
    if not torch.cuda.is_available() or "sm_120" not in torch.cuda.get_arch_list():
        parser.error("A Blackwell-capable CUDA build of PyTorch is required")
    if args.model_cache:
        expected = {
            "distilbert/distilroberta-base": (
                "distilroberta",
                "2b11ca9cf3d2cbb44cc1a93ad96aedc2894231ae6e33e2d2268c3d7b1ff97663",
            ),
            "answerdotai/ModernBERT-base": (
                "modernbert",
                "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9",
            ),
        }
        for name in args.teacher:
            subdir, checksum = expected[name]
            if sha256_file(args.model_cache / subdir / "model.safetensors") != checksum:
                parser.error(f"Incorrect checkpoint SHA-256 for {name}")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    files = {
        split: args.data_dir / f"{split}.jsonl"
        for split in ("train", "calibration", "eval", "unlabeled")
    }
    rows = {split: read_rows(path, split != "unlabeled") for split, path in files.items()}
    y = {split: targets(rows[split], device) for split in ("train", "calibration", "eval")}
    print(
        f"{torch.cuda.get_device_name()} | "
        + ", ".join(f"{split}={len(part)}" for split, part in rows.items()),
        flush=True,
    )
    logits, teacher_name, teacher_runs = fit_teacher(args, rows, y, device)
    row_features = {split: [features(row) for row in part] for split, part in rows.items()}
    student, selected_epoch = fit_student(args, row_features, y, logits, rows["train"], device)
    artifact = {
        "version": 1,
        "feature_version": FEATURE_VERSION,
        "hash_buckets": BUCKETS,
        "structural_features": STRUCTURAL,
        "labels": LABELS,
        "thresholds": [None, 1.0, 1.0, 1.0, 1.0],
        "layer1": quantize(student[0]),
        "layer2": quantize(student[2]),
    }
    model = ReferenceModel(artifact)
    calibration_prob = np.array([model.probabilities(row) for row in row_features["calibration"]])
    calibration_y = y["calibration"].cpu().numpy()
    artifact["thresholds"] = calibrate(calibration_prob, calibration_y)
    model.thresholds = artifact["thresholds"]
    calibration_scores = scores(calibration_y, route(calibration_prob, model.thresholds))
    if calibration_scores["clean_fp_rate"] >= CLEAN_FP_LIMIT:
        raise AssertionError("Calibrated student exceeded the clean false-positive limit")

    # The holdout is scored once, after the runtime artifact and cutoffs are fixed.
    eval_y = y["eval"].cpu().numpy()
    eval_prob = np.array([model.probabilities(row) for row in row_features["eval"]])
    eval_predictions = np.array([classify(prob, model.thresholds) for prob in eval_prob])
    if not np.array_equal(route(eval_prob, model.thresholds), eval_predictions):
        raise AssertionError("Evaluation and reference routing diverged")
    evaluated = scores(eval_y, eval_predictions)
    with torch.inference_mode():
        float_logits = student(dense_features(row_features["eval"], "cpu"))
    weights_bytes = encoded_json(artifact)
    eval_sources = np.array(list(map(source_group, rows["eval"])))
    report = {
        "seed": args.seed,
        "hardware": {
            "host": platform.node(),
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sklearn": sklearn.__version__,
            "cuda": torch.version.cuda,
            "unicode_version": unicodedata.unidata_version,
        },
        "corpus": {
            split: {
                "rows": len(part),
                "labels": dict(Counter(row.get("label") or "unlabeled" for row in part)),
                "sources": dict(Counter(map(source_group, part))),
                "sha256": sha256_file(files[split]),
            }
            for split, part in rows.items()
        },
        "teacher": {
            "selected_model": teacher_name,
            "candidates": teacher_runs,
            "holdout_argmax": scores(eval_y, logits["eval"].argmax(1).cpu().numpy()),
        },
        "distillation": {
            "temperature": TEMPERATURE,
            "clean_focal_weight": CLEAN_FOCAL_WEIGHT,
            "selected_student_epoch": selected_epoch,
            "soft_targets": {"train": len(logits["train"]), "unlabeled": len(logits["unlabeled"])},
        },
        "calibration": {
            "thresholds": artifact["thresholds"],
            "clean_fp_budget": CALIBRATION_FP_BUDGET,
            "minimum_junk_probability": MIN_JUNK_PROBABILITY,
            "clean_calibration_odds_multiplier": CLEAN_ODDS_MARGIN,
            "objective": "maximize mean recall across junk classes under a shared clean FP budget",
            "metrics": calibration_scores,
        },
        "student": {
            "float_holdout_argmax": scores(eval_y, float_logits.argmax(1).numpy()),
            "int8_holdout_argmax": scores(eval_y, eval_prob.argmax(1)),
            "int8_calibrated_holdout": evaluated,
            "holdout_clean_fp_limit": CLEAN_FP_LIMIT,
            "holdout_clean_fp_under_limit": evaluated["clean_fp_rate"] < CLEAN_FP_LIMIT,
            "holdout_by_source": {
                source: scores(
                    eval_y[eval_sources == source], eval_predictions[eval_sources == source]
                )
                for source in sorted(set(eval_sources))
            },
        },
        "artifact": {
            "bytes": len(weights_bytes),
            "size_kb": len(weights_bytes) / 1000,
            "size_kib": len(weights_bytes) / 1024,
            "sha256": hashlib.sha256(weights_bytes).hexdigest(),
        },
        "benchmark": benchmark(model, rows["eval"], row_features["eval"]),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "modelWeights.json").write_bytes(weights_bytes)
    (args.output_dir / "inferenceFixtures.json").write_bytes(
        encoded_json(fixtures(weights_bytes, model))
    )
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"Holdout int8 macro-F1={evaluated['macro_f1']:.4f} clean FPs={evaluated['clean_fp_count']}/{evaluated['clean_count']} ({evaluated['clean_fp_rate']:.2%})"
    )


if __name__ == "__main__":
    main()
