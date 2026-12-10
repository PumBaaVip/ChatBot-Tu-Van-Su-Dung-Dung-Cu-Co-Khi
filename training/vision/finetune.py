"""Train or smoke-test a single approved dataset/architecture run."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from training.vision.audit_data import DATASETS, ROOT, load_json, read_rows, write_json, write_rows
from training.vision.cnn_models import build_model, set_backbone_trainable
from training.vision.data_preflight import local_image, validate_mapping, validate_manifest
from training.vision.transforms import build_train_transforms, build_eval_transforms


ARCHITECTURES = ("resnet50", "mobilenet_v2", "efficientnet_b0", "densenet121", "vgg16")


class ManifestImages(Dataset):
    def __init__(self, root, rows, architecture, split):
        self.rows = [(local_image(root, row["processed_path"]), int(row["class_id"]))
                     for row in rows if row["split"] == split]
        self.transform = (build_train_transforms if split == "train" else build_eval_transforms)(architecture)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, target = self.rows[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            return self.transform(image), target


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def checkpoint_state(checkpoint, dataset, arch, mapping):
    if (checkpoint["dataset_name"], checkpoint["architecture"], checkpoint["class_to_id"]) != (
        dataset, arch, mapping,
    ):
        raise ValueError("Checkpoint dataset, architecture or class mapping differs")
    return checkpoint["model_state_dict"]


def head_keys(model):
    name, _ = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, nn.Linear)][-1]
    return name + ".weight", name + ".bias"


def transfer_weights(model, source, old_labels, new_labels):
    target = model.state_dict()
    keys = head_keys(model)
    if target.keys() != source.keys():
        raise ValueError("Incompatible model tensors")
    for key, tensor in source.items():
        if key not in keys and tensor.shape != target[key].shape:
            raise ValueError(f"Incompatible model tensor: {key}")
    retained = [(old_labels[label], new_id) for label, new_id in new_labels.items() if label in old_labels]
    if not retained:
        raise ValueError("No shared tool classes")
    transferred = dict(source)
    for key in keys:
        weights = target[key].clone()
        if source[key].shape[0] != len(old_labels) or source[key].shape[1:] != weights.shape[1:]:
            raise ValueError(f"Incompatible classifier tensor: {key}")
        for old_id, new_id in retained:
            weights[new_id].copy_(source[key][old_id])
        transferred[key] = weights
    model.load_state_dict(transferred, strict=True)
    return len(retained)


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def experiment_pass(model, loader, device, epochs_optimizer=None, scaler=None, limit=None, freeze=False):
    training = epochs_optimizer is not None
    model.train(training and not freeze)
    loss_total, correct, samples = 0.0, 0, 0
    for index, (inputs, target) in enumerate(loader):
        if limit is not None and index >= limit:
            break
        inputs, target = inputs.to(device), target.to(device)
        if training:
            epochs_optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, target)
        if training:
            scaler.scale(loss).backward()
            scaler.step(epochs_optimizer)
            scaler.update()
        loss_total += loss.item() * len(target)
        correct += (logits.argmax(1) == target).sum().item()
        samples += len(target)
    if not samples:
        raise ValueError("Empty training or validation split")
    return {"loss": loss_total / samples, "accuracy": correct / samples, "samples": samples}


def history_chart(history, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 3.3), layout="constrained")
    FigureCanvasAgg(figure)
    for ax, metric in zip(figure.subplots(1, 2), ("loss", "accuracy")):
        for split in ("train", "val"):
            ax.plot([row["epoch"] for row in history], [row[f"{split}_{metric}"] for row in history], label=split)
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
    figure.savefig(path, dpi=140)


def run(args):
    mapping = load_json(args.mapping)
    dataset = mapping["dataset_name"]
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset")
    labels = validate_mapping(mapping)
    rows = read_rows(args.manifest)
    selection = [row for row in rows if row["split"] in ("train", "val")]
    if not args.smoke and any({row["class_name"] for row in selection if row["split"] == split} != set(labels)
                              for split in ("train", "val")):
        raise ValueError("All mapped classes must occur in Train and Validation")
    leaks, conflicts = validate_manifest(args.root, selection, mapping, not args.smoke)
    if leaks or conflicts:
        raise ValueError("Training manifest contains conflicting labels or leakage")
    signature = hashlib.sha256(repr((
        [(r["sample_id"], r["split"], r["class_id"], r["sha256"]) for r in selection],
        args.arch, labels, args.seed, args.batch_size, args.lr, args.freeze_backbone, args.smoke, args.device,
    )).encode()).hexdigest()

    protected = ("models", "data", "results", ".data_staging/baseline")
    if any(args.output.resolve().is_relative_to((args.root / folder).resolve()) for folder in protected):
        raise ValueError("Write training outputs to a separate run directory")
    args.output.mkdir(parents=True, exist_ok=True)
    last_path = args.output / "last_checkpoint.pt"
    best_path = args.output / "best_model.pt"
    if (last_path.exists() or best_path.exists()) and not args.resume:
        raise ValueError("Run directory already has a checkpoint; select another directory or resume")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = build_model(args.arch, len(labels), pretrained=False)
    retained = len(labels)
    if args.resume:
        checkpoint = load_checkpoint(last_path)
        if checkpoint.get("run_signature") != signature or checkpoint.get("smoke") != args.smoke:
            raise ValueError("Resume input or training configuration changed")
        model.load_state_dict(checkpoint_state(checkpoint, dataset, args.arch, labels), strict=True)
    else:
        initial = load_checkpoint(args.initial)
        previous = load_json(args.initial_mapping)
        old_labels = previous["class_to_id"]
        state = checkpoint_state(initial, dataset, args.arch, old_labels)
        retained = transfer_weights(model, state, old_labels, labels)
        del initial, state
    set_backbone_trainable(model, args.arch, not args.freeze_backbone)
    model.to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best, history = 1, -1.0, []
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start = checkpoint["epoch"] + 1
        best, history = checkpoint["best_val_accuracy"], checkpoint["history"]
        retained = checkpoint["retained_classes"]
        del checkpoint
    if args.epochs < start:
        raise ValueError("Requested total epochs must exceed the saved epoch")
    train = ManifestImages(args.root, selection, args.arch, "train")
    val = ManifestImages(args.root, selection, args.arch, "val")
    for epoch in range(start, args.epochs + 1):
        torch.manual_seed(args.seed + epoch)
        train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(args.seed + epoch))
        val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=bool(args.smoke),
                                generator=torch.Generator().manual_seed(args.seed))
        train_metrics = experiment_pass(model, train_loader, device, optimizer, scaler, args.smoke, args.freeze_backbone)
        val_metrics = experiment_pass(model, val_loader, device, limit=args.smoke)
        scheduler.step(val_metrics["loss"])
        result = {"epoch": epoch, **{f"{split}_{key}": number
                  for split, metrics in (("train", train_metrics), ("val", val_metrics))
                  for key, number in metrics.items()}}
        history.append(result)
        improved = val_metrics["accuracy"] > best
        best = max(best, val_metrics["accuracy"])
        state = {
            "dataset_name": dataset, "architecture": args.arch, "class_to_id": labels,
            "num_classes": len(labels), "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(), "best_val_accuracy": best, "history": history,
            "run_signature": signature, "retained_classes": retained, "smoke": args.smoke,
        }
        if improved:
            atomic_save(state, best_path)
        atomic_save(state, last_path)
        print(result, flush=True)
    write_json(args.output / "class_mapping.json", mapping)
    write_rows(args.output / "history.csv", tuple(history[0]), history)
    history_chart(history, args.output / "history.png")
    write_json(args.output / "model_info.json", {
        "status": "smoke" if args.smoke else "completed", "dataset_name": dataset,
        "architecture": args.arch, "num_classes": len(labels), "best_val_accuracy": best,
    })
    write_json(args.output / "run_summary.json", {"epochs": len(history), "resumed_from": start - 1,
               "retained_classes": retained, "smoke_batches": args.smoke, "device": str(device)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    for name in ("manifest", "mapping", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--initial-mapping", type=Path)
    parser.add_argument("--arch", choices=ARCHITECTURES, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", type=int, metavar="BATCHES")
    args = parser.parse_args()
    if not args.resume and (args.initial is None or args.initial_mapping is None):
        parser.error("--initial and --initial-mapping are required unless resuming")
    if min(args.epochs, args.batch_size, args.lr, args.smoke if args.smoke is not None else 1) <= 0:
        parser.error("Training parameters must be positive")
    run(args)


if __name__ == "__main__":
    main()
