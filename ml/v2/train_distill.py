"""Train, distill and calibrate Mini-Jev v2 on the cached Beast teacher.

The fitting stages consume train, unlabeled and calibration independently of the
holdout file. The separate evaluation stage only consumes the frozen export.
"""

import argparse
import base64
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import random
import runpy
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import transformers
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import beta
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F
from training_controls import training_controls
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from verify_inference import (
    BUCKETS,
    FEATURE_VERSION,
    HEADS,
    HIDDEN,
    LINK,
    STRUCTURAL_FEATURES,
    TASTE_SCALE,
    WIDTH,
    sparse_features,
)

ROOT = Path(__file__).resolve().parent
TEACHER_NAME = "answerdotai/ModernBERT-base"
TEACHER_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
FIXED_TEMPERATURE = 2.0
WEIGHT_BITS = 7
WEIGHT_LIMIT = 650_000
TREE_LIMIT = 30_000
# Empirical risk budgets leave headroom for transfer to disjoint families.
CLEAN_FP_BUDGETS = np.array([0.004, 0.004, 0.002, 0.0025, 0.0025])
CLEAN_UNION_BUDGET = 0.015
MINIMUM_PROBABILITIES = (0.50, 0.50, 0.25, 0.35, 0.25)
# Require more confidence before the default automatic phishing hide.
OPERATING_FLOORS = (0.65, *MINIMUM_PROBABILITIES[1:])
INPUT_SCALES = (1,) * BUCKETS + TASTE_SCALE + (1, 1, 1, 1, 1, 2, 5, 1, 1, 1)
SEED = 1729


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(directory, name):
    path = directory / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty split: {path}")
    for row in rows:
        labels = row["labels"]
        if name == "unlabeled":
            if labels is not None:
                raise ValueError("Unlabeled split contains a target")
        elif labels.keys() != set(HEADS) or any(value not in (0, 1) for value in labels.values()):
            raise ValueError(f"Invalid multilabel row in {name}")
    if name != "unlabeled" and set(targets(rows).sum(axis=0)) & {0, len(rows)}:
        raise ValueError(f"Missing positive or negative support in {name}")
    return rows


def targets(rows):
    return np.asarray([[row["labels"][key] for key in HEADS] for row in rows], dtype=np.float32)


def profile(directory, splits):
    return {
        name: {
            "sha256": digest(directory / f"{name}.jsonl"),
            "rows": len(rows),
            "clean": int((~targets(rows).any(axis=1)).sum()) if name != "unlabeled" else None,
            "positives": dict(
                zip(HEADS, targets(rows).sum(axis=0).astype(int).tolist(), strict=True)
            )
            if name != "unlabeled"
            else None,
        }
        for name, rows in splits.items()
    }


def row_text(row):
    """Serialize only the context available from ordinary X post/account state."""
    context = []
    if row.get("is_reply"):
        context.append("Reply")
        if row.get("parent_text"):
            context.append("Parent: " + row["parent_text"][:180])
    author = row.get("author_handle") or ""
    op = row.get("op_handle") or ""
    shown_name = row.get("author_display_name") or ""
    op_name = row.get("op_display_name") or ""
    if author and shown_name:
        context.append(f"Author: {shown_name} (@{author.lstrip('@')})")
    if op and op_name:
        context.append(f"Original author: {op_name} (@{op.lstrip('@')})")
    if row.get("urls"):
        context.append("Expanded links: " + " ".join(row["urls"]))
    return row["text"] + ("\n[SEP] " + " | ".join(context) if context else "")


def teacher_forward(model, encoded, batch_size, device):
    model.eval()
    outputs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(encoded["input_ids"]), batch_size):
            batch = {key: tensor[start : start + batch_size] for key, tensor in encoded.items()}
            outputs.append(model(**batch).logits.float().cpu())
    return torch.cat(outputs).to(device)


def binary_loss(logits, targets, clean_weight, focal_weight):
    targets = targets.to(logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    focal = bce * (-torch.expm1(-bce)).square()
    losses = (1 - focal_weight) * bce + focal_weight * focal
    return losses.mean(dim=1) * torch.where(targets.any(dim=1), 1.0, clean_weight)


def teacher_stage(args, rows, cache, device):
    train_hash = profile(args.data, rows)

    if cache.exists() and not args.refit_teacher:
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if (
            saved["config"] != [args.seed, args.teacher_batch, args.teacher_epochs]
            or saved["corpus"] != train_hash
        ):
            raise ValueError(f"Stale cached teacher predictions: {cache}. Pass --refit-teacher.")
        return {split: tensor.to(device) for split, tensor in saved["logits"].items()}, saved[
            "info"
        ]

    set_seed(args.seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(args.model_cache),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="sdpa",
        num_labels=len(HEADS),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(HEADS)),
        label2id={name: i for i, name in enumerate(HEADS)},
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_cache, local_files_only=True, trust_remote_code=False
    )

    def tokenize(split):
        return tokenizer(
            [row_text(row) for row in rows[split]],
            truncation=True,
            max_length=112,
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(device)

    train = tokenize("train")
    calibration = tokenize("calibration")
    y = torch.from_numpy(targets(rows["train"])).to(device)
    cal_y = targets(rows["calibration"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01, fused=True)
    total_steps = args.teacher_epochs * math.ceil(len(y) / args.teacher_batch)
    scheduler = transformers.get_linear_schedule_with_warmup(
        optimizer, max(1, total_steps // 12), total_steps
    )
    started = time.perf_counter()
    history = []
    best_state = None
    best = -1
    for epoch in range(args.teacher_epochs):
        model.train()
        for idx in torch.randperm(len(y), device=device).split(args.teacher_batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**{key: tensor[idx] for key, tensor in train.items()}).logits
                loss = binary_loss(logits.float(), y[idx], 1.8, 0.45).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        probabilities = (
            teacher_forward(model, calibration, args.teacher_batch * 2, device).sigmoid().cpu()
        )
        score = float(average_precision_score(cal_y, probabilities, average="macro"))
        history.append(score)
        print(
            f"teacher epoch {epoch + 1}/{args.teacher_epochs} calibration macro AP={score:.5f}",
            flush=True,
        )
        if score > best:
            best = score
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    del best_state, optimizer
    logits = {
        split: teacher_forward(model, tokenize(split), args.teacher_batch * 2, device)
        for split in ("train", "unlabeled")
    }
    info = {
        "model": TEACHER_NAME,
        "revision": TEACHER_REVISION,
        "weights_sha256": digest(args.model_cache / "model.safetensors"),
        "epochs": args.teacher_epochs,
        "batch_size": args.teacher_batch,
        "calibration_average_precision_by_epoch": history,
        "selected_epoch": int(np.argmax(history)) + 1,
        "seconds": time.perf_counter() - started,
        "loss": "0.55 binary cross-entropy + 0.45 focal BCE (gamma 2)",
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": [args.seed, args.teacher_batch, args.teacher_epochs],
            "corpus": train_hash,
            "logits": {name: values.cpu() for name, values in logits.items()},
            "info": info,
        },
        cache,
    )
    return logits, info


def dense_matrix(rows):
    output = np.zeros((len(rows), WIDTH), dtype=np.float32)
    workers = min(6, os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for i, sparse in enumerate(pool.map(sparse_features, rows, chunksize=48)):
            if sparse:
                ids, values = zip(*sparse, strict=True)
                output[i, ids] = values
    return output


def encode_layer(values, biases):
    edge = (1 << (WEIGHT_BITS - 1)) - 1
    scale = max(float(np.max(np.abs(values))) / edge, 1e-8)
    integer = np.rint(values / scale).clip(-edge, edge).astype(np.int8)
    bits = (integer.reshape(-1, 1).astype(np.int16) >> np.arange(WEIGHT_BITS)) & 1
    packed = np.packbits(bits.astype(np.uint8), bitorder="little").tobytes()
    layer = {
        "shape": list(values.shape),
        "scale": scale,
        "weights_b64": base64.b64encode(packed).decode("ascii"),
        "bias": biases.astype(float).tolist(),
    }
    return layer, integer.astype(np.float64) * scale


def quantized_model(model, scales):
    first = model[0].weight.detach().cpu().numpy() / scales
    second = model[2].weight.detach().cpu().numpy()
    b1, b2 = (model[i].bias.detach().cpu().numpy() for i in (0, 2))
    layers = [encode_layer(values, biases) for values, biases in [(first, b1), (second, b2)]]
    return [layer for layer, _ in layers], (layers[0][1], b1, layers[1][1], b2)


def mlp_logits(inputs, layers):
    w1, b1, w2, b2 = layers
    return np.maximum(inputs.astype(np.float64) @ w1.T + b1, 0) @ w2.T + b2


def tree_rows(train, seed):
    # Keep complete families away from MLP fitting, so residuals see realistic
    # prediction errors on the structural block instead of in-sample logits.
    split = []
    for row in train:
        group = row.get("family") or row.get("source") or row["text"]
        key = hashlib.sha256(f"{seed}\x00{group}".encode()).digest()
        split.append(int.from_bytes(key[:4], "little") % 5 == 0)
    return np.asarray(split, dtype=bool)


def risk_limit_threshold(probabilities, label, clean, budget, floor):
    cap = int(np.floor(clean.sum() * budget))
    descending = np.sort(probabilities[clean])[::-1]
    safe = min(1.0, float(descending[cap]) + 2e-12)
    minimum = max(floor, safe)
    positive_candidates = probabilities[label] - 2e-12
    candidates = np.unique(np.r_[minimum, positive_candidates[positive_candidates >= minimum], 1.0])
    # At a candidate cutoff, counts can change only at sample boundaries. The
    # higher cutoff wins an F1 tie, preserving a margin for the unseen families.
    true_sorted = np.sort(probabilities[label])
    all_sorted = np.sort(probabilities)
    tp = len(true_sorted) - np.searchsorted(true_sorted, candidates, side="left")
    num_selected = len(all_sorted) - np.searchsorted(all_sorted, candidates, side="left")
    f1 = 2 * tp / (label.sum() + num_selected)
    return float(candidates[np.flatnonzero(f1 == f1.max())[-1]])


def fit_thresholds(probabilities, target, floors=MINIMUM_PROBABILITIES):
    clean = ~target.any(axis=1)
    if not clean.any():
        raise ValueError("Threshold calibration requires all-zero clean examples")
    thresholds = np.array(
        [
            risk_limit_threshold(
                probabilities[:, i],
                target[:, i].astype(bool),
                clean,
                budget,
                floors[i],
            )
            for i, budget in enumerate(CLEAN_FP_BUDGETS)
        ]
    )
    flagged = classify(probabilities, thresholds)
    if (flagged[clean].sum(axis=0) > np.floor(clean.sum() * CLEAN_FP_BUDGETS)).any():
        raise RuntimeError("Per-head calibration exceeded its false-positive budget")
    if flagged[clean].any(axis=1).sum() > np.floor(clean.sum() * CLEAN_UNION_BUDGET):
        raise RuntimeError("Calibration exceeded the union false-positive budget")
    return thresholds


def classify(probabilities, thresholds):
    return (probabilities >= thresholds) & (thresholds < 1)


def calibration_objective(logits, target):
    probabilities = expit(logits)
    thresholds = fit_thresholds(probabilities, target)
    flagged = classify(probabilities, thresholds)
    recall = (flagged * target).sum(axis=0) / target.sum(axis=0)
    ap = average_precision_score(target, probabilities, average="macro")
    return float(np.average(recall, weights=[1.8, 1.8, 1, 1, 1])), float(ap)


def source_weight(row):
    source = row["source"]
    if source == "uci-sms-collection":
        return 0.45
    if source == "training-controls":
        return 4.0
    if source.startswith("v1:programmatic"):
        return 1.0
    if source in {
        "authored-v2-scenario",
        "levelsio-handle+authored-promo",
        "authored-builder-handle-control",
        "curated-benign-link+authored-context",
    }:
        return 3.5
    return 1.8


def masked_link_view(row):
    matches = [match[0] for match in LINK.finditer(row["text"])]
    if not matches or not LINK.sub("", row["text"]).strip():
        return None
    return {
        **row,
        "text": LINK.sub(" [link] ", row["text"]),
        "urls": row.get("urls") or matches,
        "has_link": True,
    }


def audit_training_views(train, independent_splits, seed):
    # The generator checks canonical corpus rows. Separately check fitted views
    # against the same identity definitions when the holdout is unlocked.
    from generate_dataset import audit_keys

    student_rows = [
        row for row, held in zip(train, tree_rows(train, seed), strict=True) if not held
    ]
    views = [view for row in student_rows if (view := masked_link_view(row)) is not None]
    controls = list(training_controls(student_rows, seed))
    identities = defaultdict(set)
    for row in (*views, *controls):
        for kind, keys in audit_keys(row).items():
            identities[kind].update(keys)
    for name, rows in independent_splits.items():
        for row in rows:
            for kind, keys in audit_keys(row).items():
                if identities[kind].intersection(keys):
                    raise ValueError(f"Training-only {kind} overlaps {name}")


def student_batches(rows, raw, tree_mask, teacher, device, controls):
    train_indices = np.flatnonzero(~tree_mask).tolist()
    weighted = [source_weight(rows["train"][index]) for index in train_indices]
    augmented = []
    same_targets = []
    for index in train_indices:
        alternative = masked_link_view(rows["train"][index])
        if alternative is not None:
            augmented.append(alternative)
            same_targets.append(index)
    print(f"Training-only link masking added {len(augmented)} views", flush=True)
    print(f"Training-only authored controls: {len(controls)}", flush=True)
    labeled_count = len(train_indices) + len(augmented) + len(controls)
    all_x = np.concatenate(
        [
            raw["train"][train_indices],
            dense_matrix([*augmented, *controls]),
            raw["unlabeled"],
        ]
    )
    y = np.concatenate([targets(rows["train"])[train_indices + same_targets], targets(controls)])
    weights = weighted + [source_weight(rows["train"][index]) * 0.65 for index in same_targets]
    weights += [source_weight(row) for row in controls]
    soft_labeled = teacher["train"][train_indices + same_targets].div(FIXED_TEMPERATURE).sigmoid()
    soft = torch.cat(
        [
            soft_labeled,
            torch.from_numpy(targets(controls)).to(device),
            teacher["unlabeled"].div(FIXED_TEMPERATURE).sigmoid(),
        ]
    )
    scales = np.asarray(INPUT_SCALES, dtype=np.float32)
    x = torch.from_numpy(all_x / scales).to(device)
    y = torch.from_numpy(np.pad(y, ((0, len(rows["unlabeled"])), (0, 0)))).to(device)
    weights = torch.as_tensor(weights + [1.0] * len(rows["unlabeled"]), device=device)
    return x, y, soft, weights, labeled_count, scales


def student_stage(args, rows, teacher, device):
    started = time.perf_counter()
    set_seed(args.seed)
    raw = {name: dense_matrix(split_rows) for name, split_rows in rows.items()}
    tree_mask = tree_rows(rows["train"], args.seed)
    train_y = targets(rows["train"])
    cal_y = targets(rows["calibration"])
    if np.any(train_y[tree_mask].sum(axis=0) < 5) or tree_mask.sum() < 100:
        raise ValueError("Residual fitting partition has insufficient positive examples")
    controls = list(
        training_controls(
            [row for row, held in zip(rows["train"], tree_mask, strict=True) if not held],
            args.seed,
        )
    )
    fit_controls = []
    residual_controls = []
    for row, held in zip(controls, tree_rows(controls, args.seed), strict=True):
        partition = residual_controls if held and not row.get("fixed_fit") else fit_controls
        partition.append(row)
    x, y, soft, weights, train_count, scales = student_batches(
        rows,
        raw,
        tree_mask,
        teacher,
        device,
        fit_controls,
    )
    model = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, len(HEADS))).to(
        device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.025, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.student_epochs, eta_min=0.00035
    )
    history = []
    best = (-1.0, -1.0)
    best_model = None
    best_epoch = 0
    for epoch in range(args.student_epochs):
        model.train()
        for idx in torch.randperm(len(x), device=device).split(160):
            optimizer.zero_grad(set_to_none=True)
            logits = model(F.dropout(x[idx], p=0.10, training=True))
            distill = (
                F.binary_cross_entropy_with_logits(
                    logits / FIXED_TEMPERATURE, soft[idx], reduction="none"
                ).mean(dim=1)
                * FIXED_TEMPERATURE**2
            )
            labeled = idx < train_count
            hard = binary_loss(logits, y[idx], 2.5, 0.65)
            critical = F.binary_cross_entropy_with_logits(
                logits[:, :2],
                y[idx, :2],
                reduction="none",
            ).mean(dim=1)
            # Focusing on the largest clean logits protects the extreme negative
            # tail that determines useful phishing/spam operating thresholds.
            clean = labeled & ~y[idx].any(dim=1)
            clean_score = logits[:, :2].masked_fill(~clean[:, None], -30.0)
            tail = F.softplus(clean_score.topk(min(8, len(idx)), dim=0).values + 2.0).mean()
            supervised = (hard + 0.55 * critical) * labeled
            loss = ((supervised + distill * torch.where(labeled, 0.38, 0.15)) * weights[idx]).mean()
            loss += 0.24 * tail
            loss.backward()
            optimizer.step()
        scheduler.step()
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == args.student_epochs:
            exported, layers = quantized_model(model, scales)
            scores = calibration_objective(mlp_logits(raw["calibration"], layers), cal_y)
            history.append(
                {"epoch": epoch + 1, "mean_recall": scores[0], "average_precision": scores[1]}
            )
            if scores > best:
                best = scores
                best_epoch = epoch + 1
                best_model = exported, layers
            print(
                f"student epoch {epoch + 1}/{args.student_epochs} calibration recall/AP={scores}",
                flush=True,
            )
    print(f"Selected student epoch {best_epoch}", flush=True)
    return (
        best_model,
        raw,
        tree_mask,
        residual_controls,
        {
            "calibration_by_epoch": history,
            "selected_epoch": best_epoch,
            "fit_rows_including_augmented_views": train_count,
            "authored_train_only_controls": len(fit_controls),
            "distillation_temperature": FIXED_TEMPERATURE,
            "seconds": time.perf_counter() - started,
        },
    )


def export_tree(tree, multiplier):
    nodes = []

    def visit(node):
        index = len(nodes)
        nodes.append(None)
        if "leaf_value" in node:
            nodes[index] = round(node["leaf_value"] * multiplier, 10)
        else:
            if node["decision_type"] != "<=":
                raise ValueError("Compact runtime only supports numeric split tests")
            left = visit(node["left_child"])
            right = visit(node["right_child"])
            nodes[index] = [node["split_feature"], round(node["threshold"], 12), left, right]
        return index

    visit(tree)
    return nodes


def tree_features(raw, logits):
    return np.column_stack((raw[:, BUCKETS:], logits))


def predict_trees(trees, features):
    result = np.zeros(len(features))
    for nodes in trees:
        for i, row in enumerate(features):
            node = nodes[0]
            while isinstance(node, list):
                column, threshold, left, right = node
                node = nodes[left if row[column] <= threshold else right]
            result[i] += node
    return result


def residual_stage(raw, rows, tree_mask, controls, layers, seed):
    train_raw = np.concatenate([raw["train"][tree_mask], dense_matrix(controls)])
    held_rows = [row for row, held in zip(rows["train"], tree_mask, strict=True) if held] + controls
    train_logits = mlp_logits(train_raw, layers)
    cal_logits = mlp_logits(raw["calibration"], layers)
    train_x = tree_features(train_raw, train_logits)
    cal_x = tree_features(raw["calibration"], cal_logits)
    train_y = targets(held_rows)
    cal_y = targets(rows["calibration"])
    clean = ~cal_y.any(axis=1)
    sample_weights = np.asarray([source_weight(row) for row in held_rows]) * np.where(
        train_y.any(axis=1), 1.0, 2.5
    )
    trees = []
    details = []
    for head in (0, 1):
        offset = train_logits[:, head]

        def objective(residual, dataset, offset=offset):
            p = expit(offset + residual)
            return (p - dataset.get_label()) * sample_weights, np.maximum(
                p * (1 - p), 1e-6
            ) * sample_weights

        params = {
            "objective": objective,
            "boost_from_average": False,
            "learning_rate": 0.10,
            "num_leaves": 10,
            "max_depth": 4,
            "min_data_in_leaf": 14,
            "lambda_l2": 5.0,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
            "num_threads": 4,
            "seed": seed,
        }
        dataset = lgb.Dataset(train_x, label=np.ascontiguousarray(train_y[:, head]))
        learner = lgb.train(params, dataset, num_boost_round=40)
        dump = [item["tree_structure"] for item in learner.dump_model()["tree_info"]]
        best = (-1, -1)
        selected = None
        for rounds in (12, 24, 40):
            for scale in (0.60, 1.0, 1.45, 2.0, 3.0):
                candidate = [export_tree(tree, scale) for tree in dump[:rounds]]
                probabilities = expit(cal_logits[:, head] + predict_trees(candidate, cal_x))
                label = cal_y[:, head].astype(bool)
                cutoff = risk_limit_threshold(
                    probabilities,
                    label,
                    clean,
                    CLEAN_FP_BUDGETS[head],
                    MINIMUM_PROBABILITIES[head],
                )
                score = (
                    float((label & (probabilities >= cutoff) & (cutoff < 1)).sum() / label.sum()),
                    float(average_precision_score(label, probabilities)),
                )
                if score > best:
                    best = score
                    selected = candidate, rounds, scale
        candidate, rounds, scale = selected
        cal_logits[:, head] += predict_trees(candidate, cal_x)
        trees.append(candidate)
        details.append(
            {
                "head": HEADS[head],
                "trees": len(candidate),
                "scale": scale,
                "calibration_recall": best[0],
            }
        )
        print(
            f"residual {HEADS[head]} trees={len(candidate)}, scale={scale}, calibration recall/AP={best}",
            flush=True,
        )
    return trees, cal_logits, details


def fit_temperatures(logits, targets):
    def fit(logit, label):
        def loss(log_temperature):
            scaled = logit / math.exp(log_temperature)
            return float((np.logaddexp(0, scaled) - label * scaled).mean())

        result = minimize_scalar(loss, bounds=(-1.6, 2.3), method="bounded")
        if not result.success:
            raise RuntimeError("Temperature optimization failed")
        return math.exp(result.x)

    return np.array([fit(x, y) for x, y in zip(logits.T, targets.T, strict=True)])


def clean_statistics(mask):
    n = mask.size
    fp = int(mask.sum())
    return {
        "count": fp,
        "population": n,
        "rate": fp / n,
        "iid_upper_95": float(beta.ppf(0.95, fp + 1, n - fp)) if fp < n else 1.0,
    }


def score_metrics(y, probabilities, flagged):
    y = y.astype(bool)
    clean = ~y.any(axis=1)
    heads = {}
    for i, name in enumerate(HEADS):
        labels = y[:, i]
        accepted = flagged[:, i]
        tp = int((labels & accepted).sum())
        fp = int((~labels & accepted).sum())
        fn = int((labels & ~accepted).sum())
        heads[name] = {
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "pr_auc": float(average_precision_score(labels, probabilities[:, i]))
            if labels.any()
            else None,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "positives": int(labels.sum()),
            "clean_fp": clean_statistics(accepted[clean]) if clean.any() else None,
        }
    return {
        "size": len(y),
        "per_head": heads,
        "macro_f1_5_heads": float(np.mean([head["f1"] for head in heads.values()])),
        "macro_f1_original_4_heads": float(np.mean([heads[name]["f1"] for name in HEADS[1:]])),
        "mean_recall_5_heads": float(np.mean([head["recall"] for head in heads.values()])),
        "mean_recall_original_4_heads": float(
            np.mean([heads[name]["recall"] for name in HEADS[1:]])
        ),
        "union_clean_fp": clean_statistics(flagged[clean].any(axis=1)) if clean.any() else None,
    }


def calibration_recall_ceiling(y, probabilities, head):
    clean = ~y.any(axis=1)
    cap = int(clean.sum() * 0.005)
    highest_disallowed = np.sort(probabilities[clean, head])[-(cap + 1)]
    accepts = probabilities[y[:, head].astype(bool), head] > highest_disallowed
    return float(accepts.mean())


def fit(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Mini-Jev training requires the Beast CUDA environment")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    rows = {name: load_split(args.data, name) for name in ("train", "calibration", "unlabeled")}
    print(
        "Training on",
        torch.cuda.get_device_name(),
        {name: len(data) for name, data in rows.items()},
        flush=True,
    )
    teacher, teacher_info = teacher_stage(args, rows, args.teacher_cache, device)
    if args.mode == "teacher":
        return

    (quantized, layers), raw, tree_mask, controls, student_info = student_stage(
        args, rows, teacher, device
    )
    trees, raw_calibration, residual_info = residual_stage(
        raw, rows, tree_mask, controls, layers, args.seed
    )
    y = targets(rows["calibration"])
    temperatures = fit_temperatures(raw_calibration, y)
    probabilities = expit(raw_calibration / temperatures)
    cutoffs = fit_thresholds(probabilities, y, OPERATING_FLOORS)
    model = {
        "version": 2,
        "feature_version": FEATURE_VERSION,
        "hash_buckets": BUCKETS,
        "structural_features": list(STRUCTURAL_FEATURES),
        "labels": list(HEADS),
        "weight_bits": WEIGHT_BITS,
        "temperatures": temperatures.tolist(),
        "thresholds": cutoffs.tolist(),
        "layer1": quantized[0],
        "layer2": quantized[1],
        "trees": trees,
    }
    data = (compact(model) + "\n").encode()
    tree_bytes = len(compact(trees).encode())
    if len(data) >= WEIGHT_LIMIT or tree_bytes >= TREE_LIMIT:
        raise ValueError(
            f"Export budget exceeded: {len(data)} bytes, {tree_bytes} for residual trees"
        )

    from verify_inference import ReferenceModel

    runtime = ReferenceModel(model)
    for i, row in enumerate(rows["calibration"][:25]):
        expected = probabilities[i]
        actual = runtime.probabilities(sparse_features(row))
        if np.max(np.abs(expected - np.asarray(actual))) >= 1e-12:
            raise ValueError("Training predictions differ from dependency-free reference")

    args.weights.parent.mkdir(parents=True, exist_ok=True)
    args.weights.write_bytes(data)
    write_json(
        args.fit_report,
        {
            "seed": args.seed,
            "hardware": {
                "training_host": platform.node(),
                "gpu": torch.cuda.get_device_name(),
                "pytorch": torch.__version__,
                "transformers": transformers.__version__,
                "lightgbm": lgb.__version__,
            },
            "artifact": {
                "size_bytes": len(data),
                "sha256": digest(args.weights),
                "tree_bytes": tree_bytes,
            },
            "corpus": profile(args.data, rows),
            "teacher": teacher_info,
            "student": student_info,
            "residuals": {
                "fit_rows": int(tree_mask.sum()) + len(controls),
                "authored_train_only_controls": len(controls),
                "max_depth": 4,
                "models": residual_info,
            },
            "calibration": {
                "thresholds": dict(zip(HEADS, cutoffs.tolist(), strict=True)),
                "temperatures": dict(zip(HEADS, temperatures.tolist(), strict=True)),
                "clean_fp_budget_by_head": dict(zip(HEADS, CLEAN_FP_BUDGETS.tolist(), strict=True)),
                "union_clean_fp_budget": CLEAN_UNION_BUDGET,
                "minimum_operating_probability_by_head": dict(
                    zip(HEADS, OPERATING_FLOORS, strict=True)
                ),
                "maximum_recall_at_0_5_pct_clean_fp_by_head": {
                    HEADS[head]: calibration_recall_ceiling(y, probabilities, head)
                    for head in (0, 1)
                },
                "metrics": score_metrics(y, probabilities, classify(probabilities, cutoffs)),
            },
        },
    )
    print(f"Exported {len(data)} bytes including {tree_bytes} tree bytes", flush=True)


def v1_predictions(reference, weights, rows):
    runtime = reference["ReferenceModel"](weights)
    source_labels = reference["LABELS"]
    mapping = {
        "phishing_scam": None,
        "spam_bot": "spam_bot",
        "ai_slop": "ai_slop",
        "engagement_bait": "engagement_farm",
        "ragebait": "ragebait",
    }
    positions = [source_labels.index(mapping[name]) if mapping[name] else None for name in HEADS]
    probabilities, classifications, measurements = [], [], []
    for row in rows:
        before = time.perf_counter_ns()
        sparse = reference["features"](row)
        intermediate = time.perf_counter_ns()
        scores = runtime.probabilities(sparse)
        after = time.perf_counter_ns()
        measurements.append(
            ((intermediate - before) / 1e6, (after - intermediate) / 1e6, (after - before) / 1e6)
        )
        selected = reference["classify"](scores, runtime.thresholds)
        probabilities.append([scores[i] if i is not None else 0.0 for i in positions])
        classifications.append([selected == i for i in positions])
    return np.asarray(probabilities), np.asarray(classifications), np.asarray(measurements)


def v2_predictions(runtime, rows):
    measurements = []
    probabilities = []
    for row in rows:
        before = time.perf_counter_ns()
        sparse = sparse_features(row)
        intermediate = time.perf_counter_ns()
        values = runtime.probabilities(sparse)
        after = time.perf_counter_ns()
        probabilities.append(values)
        measurements.append(
            ((intermediate - before) / 1e6, (after - intermediate) / 1e6, (after - before) / 1e6)
        )
    return np.asarray(probabilities), np.asarray(measurements)


def legacy_summary(y, p, decision):
    # The historical v1 macro-F1 counts a clean class and one emitted label.
    # Simulate the same primary-output contract on the untouched legacy subset.
    clean = ~y.any(axis=1)
    primary_class = np.argmax(np.where(decision, p, -1), axis=1)
    primary_class = np.where(decision[:, 0], 0, primary_class)
    accepted = decision.any(axis=1)
    labels = np.column_stack([clean, y[:, 1:]]).astype(bool)
    primary = np.column_stack(
        [~accepted, *[accepted & (primary_class == i) for i in range(1, len(HEADS))]]
    )
    tp = (labels & primary).sum(axis=0)
    f1 = 2 * tp / (labels.sum(axis=0) + primary.sum(axis=0))
    return {
        "macro_f1_including_clean": float(f1.mean()),
        "mean_junk_recall": float((tp[1:] / labels[:, 1:].sum(axis=0)).mean()),
        "clean_fp_rate": float(accepted[clean].mean()),
    }


def evaluation(args):
    from verify_inference import ReferenceModel

    report = json.loads(args.fit_report.read_text())
    if digest(args.weights) != report["artifact"]["sha256"]:
        raise ValueError("Frozen artifact and training report do not match")
    for name, stats in report["corpus"].items():
        if digest(args.data / f"{name}.jsonl") != stats["sha256"]:
            raise ValueError(f"Fitting data changed after the artifact was frozen: {name}")

    model = json.loads(args.weights.read_text())
    runtime = ReferenceModel(model)
    rows = load_split(args.data, "eval")
    audit_training_views(
        load_split(args.data, "train"),
        {
            "calibration": load_split(args.data, "calibration"),
            "unlabeled": load_split(args.data, "unlabeled"),
            "eval": rows,
        },
        report["seed"],
    )
    actual = targets(rows)
    p2, measurements = v2_predictions(runtime, rows)
    d2 = classify(p2, np.array(model["thresholds"]))
    v1_weights_path = args.v1_root / "artifacts/modelWeights.json"
    v1_weights = json.loads(v1_weights_path.read_text())
    v1_reference = runpy.run_path(
        str(args.v1_root / "verify_inference.py"), run_name="v1_reference"
    )
    p1, d1, v1_measurements = v1_predictions(v1_reference, v1_weights, rows)
    v2 = score_metrics(actual, p2, d2)
    v1 = score_metrics(actual, p1, d1)
    v1["artifact"] = {
        "size_bytes": v1_weights_path.stat().st_size,
        "sha256": digest(v1_weights_path),
    }
    v1["per_head"]["phishing_scam"]["pr_auc"] = None

    historical = json.loads((args.v1_root / "eval_report.json").read_text())
    original = historical["student"]["int8_calibrated_holdout"]
    # Legacy macro includes the clean class and reflects a different locked split.
    report["historical_v1_locked_holdout"] = {
        "rows": historical["corpus"]["eval"]["rows"],
        "macro_f1_including_clean": original["macro_f1"],
        "mean_junk_recall": original["macro_junk_recall"],
        "clean_fp_rate": original["clean_fp_rate"],
    }
    report["corpus"].update(profile(args.data, {"eval": rows}))
    original_rows = np.array(["v1_row" in row for row in rows])
    if int(original_rows.sum()) != historical["corpus"]["eval"]["rows"]:
        raise ValueError("Frozen comparison subset does not contain the complete v1 holdout")
    original_v2 = score_metrics(actual[original_rows], p2[original_rows], d2[original_rows])
    original_v1 = score_metrics(actual[original_rows], p1[original_rows], d1[original_rows])
    for subset in (original_v1, original_v2):
        subset["per_head"]["phishing_scam"]["f1"] = None
        subset["per_head"]["phishing_scam"]["recall"] = None
        subset["macro_f1_5_heads"] = None
        subset["mean_recall_5_heads"] = None

    legacy_v1 = legacy_summary(actual[original_rows], p1[original_rows], d1[original_rows])
    legacy_v2 = legacy_summary(actual[original_rows], p2[original_rows], d2[original_rows])
    report["locked_holdout"] = {
        "v2": v2,
        "v1_same_rows": v1,
        "original_v1_holdout_subset": {
            "v2": original_v2,
            "v1": original_v1,
            "legacy_primary_macro": {"v1": legacy_v1, "v2": legacy_v2},
            "v2_minus_v1_macro_f1_original_4_heads": (
                original_v2["macro_f1_original_4_heads"] - original_v1["macro_f1_original_4_heads"]
            ),
        },
        "v2_minus_v1_macro_f1_5_heads": v2["macro_f1_5_heads"] - v1["macro_f1_5_heads"],
        "v2_minus_v1_macro_f1_original_4_heads": v2["macro_f1_original_4_heads"]
        - v1["macro_f1_original_4_heads"],
        "multi_label_rows": int((actual.sum(axis=1) > 1).sum()),
        "multi_trigger_rows": int((d2.sum(axis=1) > 1).sum()),
        "by_source": {},
        "meets_targets": {
            "phishing_recall_at_least_90_pct": v2["per_head"]["phishing_scam"]["recall"] >= 0.90,
            "phishing_clean_fp_at_most_half_pct": v2["per_head"]["phishing_scam"]["clean_fp"][
                "rate"
            ]
            <= 0.005,
            "spam_recall_at_least_80_pct": v2["per_head"]["spam_bot"]["recall"] >= 0.80,
            "spam_clean_fp_at_most_half_pct": v2["per_head"]["spam_bot"]["clean_fp"]["rate"]
            <= 0.005,
            "union_clean_fp_under_2_pct": v2["union_clean_fp"]["rate"] < 0.02,
            "macro_f1_improved_on_original_heads": v2["macro_f1_original_4_heads"]
            > v1["macro_f1_original_4_heads"],
        },
    }
    series = np.array([row["source"].split(":")[0] for row in rows])
    for source in sorted(set(series)):
        mask = series == source
        report["locked_holdout"]["by_source"][source] = score_metrics(
            actual[mask], p2[mask], d2[mask]
        )

    def benchmark(times):
        return {
            "implementation": f"CPython {platform.python_version()}, Beast single-threaded sparse reference",
            "samples": len(rows),
            **{
                name: {
                    "p50_ms": float(np.percentile(values, 50)),
                    "p95_ms": float(np.percentile(values, 95)),
                }
                for name, values in zip(("features", "forward", "end_to_end"), times.T, strict=True)
            },
        }

    report["benchmark"] = {
        "v2_python_reference": benchmark(measurements),
        "v1_same_rows_python_reference": benchmark(v1_measurements),
        "historical_v1_python_reference": historical["benchmark"],
    }
    report["method_notes"] = [
        "PR-AUC is step-integrated average precision. v1 had no phishing head.",
        "Calibration constraints and holdout rates are measured on all-zero labels.",
        "The one-sided interval assumes independent rows. Shared sources and writing families can violate that assumption.",
        "This benchmark measures pinned data from disjoint sources/families and does not estimate production X traffic prevalence.",
    ]
    write_json(args.report, report)
    print(compact(report["locked_holdout"]["meets_targets"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("teacher", "fit", "eval", "full"), default="full")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--v1-root", type=Path, default=ROOT.parent)
    parser.add_argument("--model-cache", type=Path, default=ROOT.parent / "teachers/modernbert")
    parser.add_argument("--teacher-cache", type=Path, default=ROOT / "runs/teacher_logits.pt")
    parser.add_argument("--fit-report", type=Path, default=ROOT / "runs/fit_report.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts/modelWeights.json")
    parser.add_argument("--report", type=Path, default=ROOT / "eval_report.json")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--teacher-epochs", type=int, default=3)
    parser.add_argument("--teacher-batch", type=int, default=96)
    parser.add_argument("--student-epochs", type=int, default=44)
    parser.add_argument("--refit-teacher", action="store_true")
    args = parser.parse_args()
    if args.mode in ("teacher", "fit", "full"):
        fit(args)
    if args.mode in ("eval", "full"):
        evaluation(args)


if __name__ == "__main__":
    main()
