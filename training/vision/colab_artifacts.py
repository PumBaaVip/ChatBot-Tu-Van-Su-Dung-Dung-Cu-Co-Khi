"""Verify legacy checkpoints and exchange a portable, isolated Colab run."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import torch

from training.vision.audit_data import DATASETS, ROOT, STAGING, load_json, read_rows, sha256, write_json
from training.vision.cnn_models import build_model
from training.vision.data_preflight import local_image
from training.vision.finetune import ARCHITECTURES, checkpoint_state, head_keys, load_checkpoint, transfer_weights


ARTIFACTS = ("best_model.pt", "last_checkpoint.pt", "class_mapping.json", "model_info.json",
             "history.csv", "history.png", "run_summary.json")


def audit_checkpoints():
    from torch._subclasses.fake_tensor import FakeTensorMode

    report = []
    for ds in DATASETS:
        old = load_json(ROOT / "models" / ds / "class_mapping.json")["class_to_id"]
        current = load_json(STAGING / "recovery" / ds / "class_mapping.json")["class_to_id"]
        for arch in ARCHITECTURES:
            result = {"dataset": ds, "architecture": arch}
            with torch.device("meta"):
                reference = build_model(arch, len(old), pretrained=False)
                expanded = build_model(arch, len(current) + 1, pretrained=False)
            expected = reference.state_dict()
            for filename in ("best_model.pt", "last_checkpoint.pt"):
                with FakeTensorMode():
                    checkpoint = load_checkpoint(ROOT / "models" / ds / arch / filename)
                state = checkpoint_state(checkpoint, ds, arch, old)
                if set(state) != set(expected) or any(state[k].shape != v.shape for k, v in expected.items()):
                    raise ValueError(f"Shape mismatch: {ds}/{arch}/{filename}")
                result[filename] = {
                    "epoch": checkpoint["epoch"], "tensor_count": len(state),
                    "optimizer": "optimizer_state_dict" in checkpoint, "scheduler": "scheduler_state_dict" in checkpoint,
                }
            with torch.device("meta"):
                probe = {**current, "__head_shape_probe__": len(current)}
                retained = transfer_weights(expanded, expected, old, probe)
            result.update(working_classes=len(current), retained_classes=retained,
                          expanded_head_shape=list(expanded.state_dict()[head_keys(expanded)[0]].shape))
            report.append(result)
            print(ds, arch, "verified", flush=True)
    write_json(STAGING / "recovery" / "checkpoint_audit.json", report)


def pack(dataset, arch, output, manifest=None):
    staged = STAGING / "recovery" / dataset
    source = ROOT / "models" / dataset
    manifest = manifest or staged / "working_manifest.csv"
    rows = [row for row in read_rows(manifest) if row["split"] in ("train", "val")]
    if not rows:
        raise ValueError("No Train/Validation rows for the Colab bundle")
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    files = {
        "run_inputs/class_mapping.json": staged / "class_mapping.json",
        "run_inputs/initial_mapping.json": source / "class_mapping.json",
        "run_inputs/initial.pt": source / arch / "best_model.pt",
    }
    for path in (ROOT / "training").rglob("*.py"):
        files[path.relative_to(ROOT).as_posix()] = path
    files["training/vision/data_taxonomy.json"] = ROOT / "training/vision/data_taxonomy.json"
    for row in rows:
        relative = row["processed_path"]
        files[relative] = local_image(ROOT, relative)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x") as bundle:
        for name, path in files.items():
            bundle.write(path, name)
        bundle.writestr("run_inputs/working_manifest.csv", text.getvalue())
        bundle.writestr("run_inputs/identity.json", json.dumps({"dataset": dataset, "architecture": arch}))
    with ZipFile(output) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Colab input archive failed ZIP verification")
    print(f"Packed {len(files)} files into {output}")


def export_run(run, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x") as bundle:
        checksums = {name: sha256(run / name) for name in ARTIFACTS}
        for name in ARTIFACTS:
            bundle.write(run / name, name)
        bundle.writestr("checksums.json", json.dumps(checksums))


def import_run(archive, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp, ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(ARTIFACTS) + 1 or set(names) != {*ARTIFACTS, "checksums.json"}:
            raise ValueError("Unexpected run archive entries")
        if bundle.getinfo("checksums.json").file_size > 65536:
            raise ValueError("Invalid checksum manifest size")
        checksums = json.loads(bundle.read("checksums.json"))
        extracted = Path(temp) / "verified"
        extracted.mkdir()
        for name in ARTIFACTS:
            with bundle.open(name) as source, (extracted / name).open("wb") as destination:
                shutil.copyfileobj(source, destination)
            if sha256(extracted / name) != checksums[name]:
                raise ValueError(f"Run archive checksum differs: {name}")
        info = load_json(extracted / "model_info.json")
        mapping = load_json(extracted / "class_mapping.json")
        checkpoint = load_checkpoint(extracted / "best_model.pt")
        checkpoint_state(checkpoint, mapping["dataset_name"], info["architecture"], mapping["class_to_id"])
        del checkpoint  # Close the memory mapping before moving files on Windows.
        extracted.rename(output)
    print(f"Imported validated {info['status']} checkpoint into {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    pack_args = commands.add_parser("pack")
    pack_args.add_argument("--dataset", choices=DATASETS, required=True)
    pack_args.add_argument("--arch", choices=ARCHITECTURES, required=True)
    pack_args.add_argument("--output", type=Path, required=True)
    pack_args.add_argument("--manifest", type=Path)
    export_args = commands.add_parser("export")
    export_args.add_argument("--run", type=Path, required=True)
    export_args.add_argument("--output", type=Path, required=True)
    import_args = commands.add_parser("import")
    import_args.add_argument("--archive", type=Path, required=True)
    import_args.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        audit_checkpoints()
    elif args.command == "pack":
        pack(args.dataset, args.arch, args.output, args.manifest)
    elif args.command == "export":
        export_run(args.run, args.output)
    else:
        if not args.output.resolve().is_relative_to((STAGING / "recovery").resolve()):
            parser.error("Import target must be inside the recovery staging directory")
        import_run(args.archive, args.output)


if __name__ == "__main__":
    main()
