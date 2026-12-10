"""Evaluate a fixed model on a historical or independently collected manifest."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader

from training.vision.audit_data import ROOT, load_json, read_rows, sha256, write_json, write_rows
from training.vision.cnn_models import build_model
from training.vision.data_preflight import local_image
from training.vision.finetune import ManifestImages, checkpoint_state, load_checkpoint


def evaluate(model, loader, device, labels, active_labels, historic_labels, limit=None):
    model.eval()
    codes = {i: label for label, i in labels.items()}
    truth, predictions = [], []
    correct_topk, milliseconds = 0, 0.0
    with torch.inference_mode():
        for index, (images, target) in enumerate(loader):
            if limit and index >= limit:
                break
            images = images.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            logits = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            milliseconds += (time.perf_counter() - start) * 1000
            top = logits.topk(min(3, len(codes)), dim=1).indices.cpu()
            correct_topk += (top == target[:, None]).any(1).sum().item()
            truth.extend(codes[i] for i in target.tolist())
            predictions.extend(codes[i] for i in top[:, 0].tolist())
    if not truth:
        raise ValueError("No evaluation samples")
    accuracy = sum(x == y for x, y in zip(truth, predictions)) / len(truth)
    observed_labels = [label for label in active_labels if label in set(truth)]
    metrics = classification_report(truth, predictions, labels=observed_labels, output_dict=True, zero_division=0)
    matrix_labels = sorted(set(truth) | set(predictions))
    cohorts = {}
    for name, condition in (("old", True), ("new", False)):
        hits = [x == y for x, y in zip(truth, predictions) if (x in historic_labels) == condition]
        cohorts[name] = {"samples": len(hits), "top1_accuracy": sum(hits) / len(hits) if hits else None}
    return {
        "samples": len(truth), "accuracy": accuracy, "top1_accuracy": accuracy,
        "top3_accuracy": correct_topk / len(truth), "inference_ms_per_image": milliseconds / len(truth),
        "macro_precision": metrics["macro avg"]["precision"], "macro_recall": metrics["macro avg"]["recall"],
        "macro_f1": metrics["macro avg"]["f1-score"],
        "per_class": {k: metrics[k] for k in observed_labels}, "cohorts": cohorts,
        "missing_truth_labels": sorted(set(active_labels) - set(truth)),
        "confusion_labels": matrix_labels, "confusion_matrix": confusion_matrix(
            truth, predictions, labels=matrix_labels,
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    for name in ("manifest", "mapping", "checkpoint", "historical-mapping", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--kind", choices=("historical", "independent", "validation-smoke"), required=True)
    parser.add_argument("--shared-only", action="store_true")
    parser.add_argument("--compare-mapping", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    mapping = load_json(args.mapping)
    history = load_json(args.historical_mapping)
    if mapping["dataset_name"] != history["dataset_name"]:
        raise ValueError("Incompatible dataset reference")
    ckpt = load_checkpoint(args.checkpoint)
    labels = mapping["class_to_id"]
    if ckpt.get("smoke") and args.kind != "validation-smoke":
        raise ValueError("Smoke checkpoints can only produce validation smoke metrics")
    comparison = load_json(args.compare_mapping) if args.compare_mapping else history
    if comparison["dataset_name"] != mapping["dataset_name"]:
        raise ValueError("Comparison mapping is for a different dataset")
    selected_labels = sorted(set(labels) & set(comparison["class_to_id"])) if args.shared_only else list(labels)
    split = "val" if args.kind == "validation-smoke" else "test"
    source = [row for row in read_rows(args.manifest) if row["split"] == split]
    if args.kind == "independent" and any(
        row.get("origin") != "external_independent" or not row.get("source_url") for row in source
    ):
        raise ValueError("Independent evaluation requires provenance-listed external images")
    rows = [{**row, "class_id": labels[row["class_name"]]} for row in source if row["class_name"] in selected_labels]
    if any(sha256(local_image(args.root, row["processed_path"])) != row["sha256"] for row in rows):
        raise ValueError("Evaluation image checksum mismatch")
    device = torch.device(args.device)
    model = build_model(ckpt["architecture"], len(labels), pretrained=False)
    model.load_state_dict(checkpoint_state(ckpt, mapping["dataset_name"], ckpt["architecture"], labels))
    model.to(device)
    loader = DataLoader(ManifestImages(args.root, rows, ckpt["architecture"], split), batch_size=args.batch_size)
    report = evaluate(model, loader, device, labels, selected_labels, history["class_to_id"],
                      limit=1 if args.kind == "validation-smoke" else None)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "evaluation.json", {"kind": args.kind, "shared_only": args.shared_only,
               "dataset": mapping["dataset_name"], "architecture": ckpt["architecture"], **report})
    fields = report["confusion_labels"]
    write_rows(args.output / "confusion.csv", ("actual", *fields),
               [{"actual": name, **dict(zip(fields, row))}
                for name, row in zip(fields, report["confusion_matrix"])])
    print(f"{args.kind}: evaluated {report['samples']} samples")


if __name__ == "__main__":
    main()
