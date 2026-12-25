#!/usr/bin/env python3
"""Train an MLP to predict which sequential model best fits each sample.

The input is built from the three ordered embedding HDF5 files. Each modality
is masked-mean-pooled over residues, then concatenated as HLA -> peptide -> TCR
(960 + 960 + 768), followed by three modality-presence indicators when
those flags are present. The MLP is input_dim -> 1024 -> 512 -> 256 -> 128 -> 64
-> 32 -> 3, with a residual block in the 1024-D space.
The data is split by sequence group into stratified 80% train and 20% validation
sets; early stopping and final metrics use the validation set.

Rows appearing in more than one model file are treated as tied winners and
receive a soft target over those classes. Exact sample rows are deduplicated;
identical sequence triples are kept in the same train or validation split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "reports/sequential_best_sample_winners_20261126/ordered_embeddings"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/model_selection_mlp_20261127"
CLASS_FILES = (
    (1, "stage_MOE_PT", "stage_MOE_PT_HLA_peptide_TCR_embeddings.h5"),
    (2, "stage_MOE_consis", "stage_MOE_consis_HLA_peptide_TCR_embeddings.h5"),
    (3, "stage_final", "stage_final_HLA_peptide_TCR_embeddings.h5"),
)
SEGMENTS = (("HLA", 960), ("peptide", 960), ("TCR", 768))
PRESENCE_DIM = len(SEGMENTS)
INPUT_DIM = sum(dim for _, dim in SEGMENTS) + PRESENCE_DIM
PREP_VERSION = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--prepared-data-dir", type=Path, default=None,
                        help="Load an existing prepared feature store")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda[:index]")
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--rebuild-features", action="store_true")
    return parser.parse_args()


def decode_text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def stable_key(parts: Sequence[str]) -> str:
    # JSON encoding avoids delimiter collisions in sequence/source fields.
    return json.dumps(list(parts), ensure_ascii=False, separators=(",", ":"))


def input_signature(input_dir: Path, train_fraction: float, validation_fraction: float, seed: int) -> dict:
    files = []
    for _, model_name, filename in CLASS_FILES:
        path = (input_dir / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        files.append({
            "model": model_name,
            "path": str(path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    return {
        "prep_version": PREP_VERSION,
        "input_dim": INPUT_DIM,
        "split": {"train_fraction": train_fraction, "validation_fraction": validation_fraction, "seed": seed},
        "files": files,
    }


def maybe_prepare_features(args: argparse.Namespace) -> Path:
    prepared = args.output_dir / "prepared_data"
    manifest_path = prepared / "manifest.json"
    signature = input_signature(
        args.input_dir, args.train_fraction, args.validation_fraction, args.seed
    )
    if prepared.exists() and not args.rebuild_features:
        if not manifest_path.is_file():
            raise RuntimeError(
                f"Incomplete prepared data directory: {prepared}; rerun with --rebuild-features"
            )
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("input_signature") != signature or manifest.get("complete") is not True:
            raise RuntimeError(
                f"Prepared data does not match current HDF5 inputs: {prepared}; "
                "rerun with --rebuild-features"
            )
        print(f"Reusing prepared feature store: {prepared}", flush=True)
        return prepared
    if prepared.exists():
        shutil.rmtree(prepared)
    temporary = prepared.with_name(prepared.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        manifest = prepare_feature_store(args, temporary, signature)
        manifest["complete"] = True
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
        temporary.replace(prepared)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return prepared


def pool_sample(flat: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    feature = np.zeros(INPUT_DIM, dtype=np.float32)
    offset = 0
    output_offset = 0
    for segment_index, ((_, dim), raw_length) in enumerate(zip(SEGMENTS, lengths)):
        length = int(raw_length)
        value_count = length * dim
        if length:
            segment = flat[offset:offset + value_count].reshape(length, dim)
            feature[output_offset:output_offset + dim] = segment.mean(axis=0, dtype=np.float32)
            feature[sum(item_dim for _, item_dim in SEGMENTS) + segment_index] = 1.0
        offset += value_count
        output_offset += dim
    if offset != flat.size:
        raise ValueError(f"Packed sample has {flat.size} values, segment lengths require {offset}")
    if not np.isfinite(feature).all():
        raise ValueError("Non-finite value found in pooled embedding")
    return feature.astype(np.float16)


def validate_embedding_file(handle: h5py.File, model_name: str) -> dict:
    if decode_text(handle.attrs.get("format", "")) != "ordered_flat_residue_embedding_v1":
        raise ValueError(f"{model_name}: unsupported embedding format")
    if decode_text(handle.attrs.get("model_name", "")) != model_name:
        raise ValueError(f"{model_name}: HDF5 model_name does not match file role")
    order = json.loads(decode_text(handle.attrs["segment_order"]))
    dims = json.loads(decode_text(handle.attrs["segment_dimensions"]))
    expected_names = [name for name, _ in SEGMENTS]
    expected_dims = [dim for _, dim in SEGMENTS]
    if order != expected_names or dims != expected_dims:
        raise ValueError(f"{model_name}: unexpected segment order/dimensions {order}/{dims}")
    required = {"flat_embeddings", "offsets", "segment_lengths", "metadata"}
    if not required.issubset(handle.keys()):
        raise ValueError(f"{model_name}: required HDF5 datasets are missing")
    for field in ("peptide", "HLA", "TCR", "label", "source"):
        if field not in handle["metadata"]:
            raise ValueError(f"{model_name}: metadata/{field} is missing")
    n = int(handle.attrs["sample_count"])
    if handle["offsets"].shape != (n + 1,) or handle["segment_lengths"].shape != (n, len(SEGMENTS)):
        raise ValueError(f"{model_name}: HDF5 sample arrays have inconsistent shapes")
    return {
        "esmc_checkpoint_fingerprint": decode_text(handle.attrs["esmc_checkpoint_fingerprint"]),
        "tcr_bert_checkpoint_fingerprint": decode_text(handle.attrs["tcr_bert_checkpoint_fingerprint"]),
        "sample_count": n,
    }


def prepare_feature_store(args: argparse.Namespace, output_dir: Path, signature: dict) -> dict:
    total_rows = 0
    for _, _, filename in CLASS_FILES:
        with h5py.File(args.input_dir / filename, "r") as source:
            total_rows += int(source.attrs["sample_count"])
    feature_path = output_dir / "features.dat"
    feature_map = np.memmap(feature_path, mode="w+", dtype=np.float16, shape=(total_rows, INPUT_DIM))
    db_path = output_dir / "samples.sqlite"
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA cache_size=-100000")
    connection.executescript("""
        CREATE TABLE samples (
            sample_key TEXT PRIMARY KEY,
            group_key TEXT NOT NULL,
            feature_index INTEGER NOT NULL UNIQUE,
            class_mask INTEGER NOT NULL,
            source TEXT NOT NULL,
            peptide TEXT NOT NULL,
            hla TEXT NOT NULL,
            tcr TEXT NOT NULL,
            original_label INTEGER NOT NULL
        );
        CREATE INDEX samples_group_key ON samples(group_key);
        CREATE TABLE groups (
            group_key TEXT PRIMARY KEY,
            class_mask INTEGER NOT NULL,
            sample_count INTEGER NOT NULL,
            split TEXT
        );
    """)
    fingerprint_pair = None
    unique_count = 0
    total_input_rows = 0
    class_input_rows = {name: 0 for _, name, _ in CLASS_FILES}
    class_masks = {name: 1 << index for index, (_, name, _) in enumerate(CLASS_FILES)}
    try:
        for _, model_name, filename in CLASS_FILES:
            file_path = args.input_dir / filename
            bit = class_masks[model_name]
            with h5py.File(file_path, "r") as handle:
                fingerprints = validate_embedding_file(handle, model_name)
                current_pair = (
                    fingerprints["esmc_checkpoint_fingerprint"],
                    fingerprints["tcr_bert_checkpoint_fingerprint"],
                )
                if fingerprint_pair is None:
                    fingerprint_pair = current_pair
                elif current_pair != fingerprint_pair:
                    raise ValueError("Input embedding files use different PLM checkpoints")
                meta = handle["metadata"]
                flat_dataset = handle["flat_embeddings"]
                offsets_dataset = handle["offsets"]
                lengths_dataset = handle["segment_lengths"]
                n = fingerprints["sample_count"]
                for start in range(0, n, args.feature_batch_size):
                    end = min(start + args.feature_batch_size, n)
                    offsets = offsets_dataset[start:end + 1].astype(np.uint64, copy=False)
                    lengths_batch = lengths_dataset[start:end]
                    block_start, block_end = int(offsets[0]), int(offsets[-1])
                    flat_block = flat_dataset[block_start:block_end]
                    connection.execute("BEGIN")
                    try:
                        for local_index, row_index in enumerate(range(start, end)):
                            peptide = decode_text(meta["peptide"][row_index])
                            hla = decode_text(meta["HLA"][row_index])
                            tcr = decode_text(meta["TCR"][row_index])
                            source = decode_text(meta["source"][row_index])
                            raw_label = int(meta["label"][row_index])
                            if raw_label not in (0, 1):
                                raise ValueError(f"{file_path}: invalid binary label {raw_label}")
                            sample_key = stable_key((source, str(raw_label), peptide, hla, tcr))
                            group_key = stable_key((peptide, hla, tcr))
                            cursor = connection.execute(
                                """INSERT INTO samples (
                                      sample_key, group_key, feature_index, class_mask,
                                      source, peptide, hla, tcr, original_label
                                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                   ON CONFLICT(sample_key) DO UPDATE SET
                                      class_mask = samples.class_mask | excluded.class_mask
                                   RETURNING feature_index""",
                                (sample_key, group_key, unique_count, bit,
                                 source, peptide, hla, tcr, raw_label),
                            )
                            feature_index = int(cursor.fetchone()[0])
                            if feature_index == unique_count:
                                relative_start = int(offsets[local_index]) - block_start
                                relative_end = int(offsets[local_index + 1]) - block_start
                                sample_flat = flat_block[relative_start:relative_end]
                                feature_map[feature_index] = pool_sample(
                                    sample_flat, lengths_batch[local_index]
                                )
                                unique_count += 1
                            total_input_rows += 1
                            class_input_rows[model_name] += 1
                        connection.commit()
                    except Exception:
                        connection.rollback()
                        raise
                    if (total_input_rows // args.feature_batch_size) % 250 == 0:
                        feature_map.flush()
                        print(
                            f"Encoded feature rows {total_input_rows:,}/{total_rows:,}; "
                            f"unique={unique_count:,}", flush=True
                        )
            feature_map.flush()
            print(f"Loaded {model_name}: {class_input_rows[model_name]:,} rows", flush=True)

        # A group is an identical sequence triple even if it appears in another
        # source split or has more than one assay label. Keep each group in one split.
        rows = connection.execute(
            "SELECT group_key, class_mask FROM samples ORDER BY feature_index"
        )
        for group_key, class_mask in rows:
            connection.execute(
                """INSERT INTO groups(group_key, class_mask, sample_count) VALUES (?, ?, 1)
                   ON CONFLICT(group_key) DO UPDATE SET
                   class_mask = groups.class_mask | excluded.class_mask,
                   sample_count = groups.sample_count + 1""",
                (group_key, class_mask),
            )
        connection.commit()
        splits = assign_group_splits(connection, args.train_fraction, args.validation_fraction, args.seed)
        targets_path = output_dir / "targets.npy"
        targets = np.lib.format.open_memmap(
            targets_path, mode="w+", dtype=np.float32, shape=(unique_count, 3)
        )
        split_indices = {name: [] for name in ("train", "validation")}
        for feature_index, class_mask, split in connection.execute(
            """SELECT s.feature_index, s.class_mask, g.split
               FROM samples AS s JOIN groups AS g USING(group_key)
               ORDER BY s.feature_index"""
        ):
            active = [i for i in range(3) if class_mask & (1 << i)]
            if not active:
                raise ValueError("A sample has no model class label")
            targets[int(feature_index)] = 0.0
            targets[int(feature_index), active] = 1.0 / len(active)
            split_indices[split].append(int(feature_index))
        targets.flush()
        np.savez_compressed(
            output_dir / "splits.npz",
            **{name: np.asarray(indices, dtype=np.int64) for name, indices in split_indices.items()},
        )
        feature_map.flush()
        del targets
        del feature_map
        connection.close()
        with feature_path.open("r+b") as file_handle:
            file_handle.truncate(unique_count * INPUT_DIM * np.dtype(np.float16).itemsize)
        count_connection = sqlite3.connect(db_path)
        try:
            group_count = int(count_connection.execute("SELECT COUNT(*) FROM groups").fetchone()[0])
        finally:
            count_connection.close()
        class_mass = np.asarray(
            np.load(output_dir / "targets.npy", mmap_mode="r").sum(axis=0),
            dtype=np.float64,
        )
        return {
            "input_signature": signature,
            "unique_sample_count": unique_count,
            "unique_sequence_group_count": group_count,
            "input_rows_by_model": class_input_rows,
            "split_counts": {name: len(index) for name, index in split_indices.items()},
            "train_class_mass": class_mass.tolist(),
            "input_dim": INPUT_DIM,
            "feature_dtype": "float16",
            "feature_layout": "mean(HLA)[960] + mean(peptide)[960] + mean(TCR)[768] + presence[3]",
            "tied_samples_use_soft_targets": True,
            "group_split_key": "(peptide, HLA, TCR)",
            "plm_fingerprints": {
                "ESMC-300M": fingerprint_pair[0],
                "TCR-BERT": fingerprint_pair[1],
            },
        }
    except Exception:
        try:
            connection.close()
        except Exception:
            pass
        del feature_map
        raise


def assign_group_splits(connection: sqlite3.Connection, train_fraction: float,
                        validation_fraction: float, seed: int) -> dict:
    buckets: Dict[int, List[str]] = {0: [], 1: [], 2: []}
    for group_key, class_mask, sample_count in connection.execute(
        "SELECT group_key, class_mask, sample_count FROM groups"
    ):
        active = [i for i in range(3) if class_mask & (1 << i)]
        # The first active class is used only for stratified split allocation;
        # tied examples retain a soft target during training/evaluation.
        primary = active[0]
        buckets[primary].append((group_key, int(sample_count)))
    rng = np.random.default_rng(seed)
    for class_index, groups in buckets.items():
        if len(groups) < 2:
            raise ValueError(
                f"Class {class_index + 1} has fewer than 2 sequence groups; cannot split"
            )
        order = rng.permutation(len(groups))
        shuffled = [groups[int(i)] for i in order]
        total_samples = sum(weight for _, weight in shuffled)
        target_train_samples = total_samples * train_fraction
        cumulative = np.cumsum([weight for _, weight in shuffled], dtype=np.int64)
        boundaries = np.arange(1, len(shuffled), dtype=np.int64)
        n_train_groups = int(boundaries[np.argmin(np.abs(cumulative[boundaries - 1] - target_train_samples))])
        groups_for_split = (
            [(key, "train") for key, _ in shuffled[:n_train_groups]]
            + [(key, "validation") for key, _ in shuffled[n_train_groups:]]
        )
        connection.executemany("UPDATE groups SET split = ? WHERE group_key = ?",
                               [(split, key) for key, split in groups_for_split])
    connection.commit()
    return {name: sum(1 for _ in connection.execute("SELECT 1 FROM groups WHERE split = ?", (name,)))
            for name in ("train", "validation")}


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int = INPUT_DIM, dropout: float = 0.3, num_classes: int = 3):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, 1024)
        self.input_norm = nn.LayerNorm(1024)
        self.residual_norm = nn.LayerNorm(1024)
        self.residual_fc1 = nn.Linear(1024, 1024)
        self.residual_fc2 = nn.Linear(1024, 1024)
        self.residual_dropout = nn.Dropout(dropout)
        self.norm_512 = nn.LayerNorm(512)
        self.fc_512 = nn.Linear(1024, 512)
        self.dropout_512 = nn.Dropout(dropout)
        self.norm_256 = nn.LayerNorm(256)
        self.fc_256 = nn.Linear(512, 256)
        self.dropout_256 = nn.Dropout(dropout)
        self.norm_128 = nn.LayerNorm(128)
        self.fc_128 = nn.Linear(256, 128)
        self.dropout_128 = nn.Dropout(dropout)
        self.norm_64 = nn.LayerNorm(64)
        self.fc_64 = nn.Linear(128, 64)
        self.dropout_64 = nn.Dropout(dropout)
        self.norm_32 = nn.LayerNorm(32)
        self.fc_32 = nn.Linear(64, 32)
        self.dropout_32 = nn.Dropout(dropout)
        self.output = nn.Linear(32, num_classes)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.input_norm(self.input_layer(x)))
        residual = self.residual_norm(hidden)
        residual = self.activation(self.residual_fc1(residual))
        residual = self.residual_dropout(residual)
        residual = self.residual_fc2(residual)
        hidden = self.activation(hidden + self.residual_dropout(residual))
        hidden = self.dropout_512(self.activation(self.norm_512(self.fc_512(hidden))))
        hidden = self.dropout_256(self.activation(self.norm_256(self.fc_256(hidden))))
        hidden = self.dropout_128(self.activation(self.norm_128(self.fc_128(hidden))))
        hidden = self.dropout_64(self.activation(self.norm_64(self.fc_64(hidden))))
        hidden = self.dropout_32(self.activation(self.norm_32(self.fc_32(hidden))))
        return self.output(hidden)


def load_prepared(prepared: Path) -> Tuple[np.memmap, np.ndarray, dict]:
    manifest = json.loads((prepared / "manifest.json").read_text())
    count = int(manifest["unique_sample_count"])
    input_dim = int(manifest["input_dim"])
    features = np.memmap(
        prepared / "features.dat", mode="r", dtype=np.float16, shape=(count, input_dim)
    )
    targets = np.load(prepared / "targets.npy", mmap_mode="r")
    if targets.shape != (count, 3):
        raise ValueError(f"Prepared targets have unexpected shape: {targets.shape}")
    with np.load(prepared / "splits.npz") as arrays:
        splits = {name: arrays[name].copy() for name in ("train", "validation")}
    return features, targets, {"manifest": manifest, "splits": splits}


def batch_features(features: np.memmap, targets: np.ndarray, indices: np.ndarray,
                   mean: np.ndarray, scale: np.ndarray, device: torch.device):
    x = np.asarray(features[indices], dtype=np.float32)
    x -= mean
    x /= scale
    y = np.asarray(targets[indices], dtype=np.float32)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def compute_scaler(features: np.memmap, indices: np.ndarray, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    input_dim = features.shape[1]
    sum_x = np.zeros(input_dim, dtype=np.float64)
    sum_sq = np.zeros(input_dim, dtype=np.float64)
    count = 0
    for start in range(0, len(indices), batch_size):
        batch = np.asarray(features[indices[start:start + batch_size]], dtype=np.float64)
        sum_x += batch.sum(axis=0)
        sum_sq += np.square(batch).sum(axis=0)
        count += len(batch)
    mean = sum_x / max(count, 1)
    variance = np.maximum(sum_sq / max(count, 1) - mean * mean, 1e-12)
    scale = np.sqrt(variance)
    scale[scale < 1e-6] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def class_weights(targets: np.ndarray, indices: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    counts = np.zeros(3, dtype=np.float64)
    for start in range(0, len(indices), batch_size):
        counts += np.asarray(targets[indices[start:start + batch_size]], dtype=np.float64).sum(axis=0)
    if np.any(counts <= 0):
        raise ValueError(f"Training split lacks a class: {counts.tolist()}")
    weights = counts.sum() / (3.0 * counts)
    weights /= weights.mean()
    return weights.astype(np.float32)


def evaluate(model: nn.Module, features: np.memmap, targets: np.ndarray, indices: np.ndarray,
             mean: np.ndarray, scale: np.ndarray, weights: torch.Tensor,
             batch_size: int, device: torch.device) -> dict:
    model.eval()
    losses, total = 0.0, 0
    soft_correct = 0.0
    hard_correct = 0
    confusion = np.zeros((3, 3), dtype=np.int64)
    soft_class_mass = np.zeros(3, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            x, target = batch_features(features, targets, batch_indices, mean, scale, device)
            logits = model(x)
            log_probs = F.log_softmax(logits, dim=1)
            per_item_loss = -(target * weights * log_probs).sum(dim=1)
            losses += float(per_item_loss.sum().item())
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)
            soft_correct += float(target.gather(1, predictions[:, None]).sum().item())
            hard_labels = target.argmax(dim=1)
            hard_correct += int((predictions == hard_labels).sum().item())
            pred_np = predictions.cpu().numpy()
            label_np = hard_labels.cpu().numpy()
            np.add.at(confusion, (label_np, pred_np), 1)
            soft_class_mass += target.sum(dim=0).cpu().numpy()
            total += len(batch_indices)
    tp = np.diag(confusion).astype(np.float64)
    precision = tp / np.maximum(confusion.sum(axis=0), 1)
    recall = tp / np.maximum(confusion.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "samples": total,
        "weighted_soft_cross_entropy": losses / max(total, 1),
        "soft_accuracy_ties_count_as_fractional_correct": soft_correct / max(total, 1),
        "argmax_accuracy": hard_correct / max(total, 1),
        "macro_f1_argmax_targets": float(f1.mean()),
        "per_class": {
            str(i + 1): {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                         "soft_target_mass": float(soft_class_mass[i])}
            for i in range(3)
        },
        "confusion_matrix_argmax_targets": confusion.tolist(),
    }


def train(args: argparse.Namespace) -> None:
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1 or args.feature_batch_size < 1:
        raise ValueError("batch size, epochs, patience, and feature batch size must be positive")
    if not 0 < args.train_fraction < 1 or not 0 < args.validation_fraction < 1:
        raise ValueError("train and validation fractions must be between zero and one")
    if not math.isclose(args.train_fraction + args.validation_fraction, 1.0, abs_tol=1e-8):
        raise ValueError("train_fraction + validation_fraction must equal 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepared = args.prepared_data_dir or maybe_prepare_features(args)
    if not (prepared / "manifest.json").is_file():
        raise FileNotFoundError(f"Prepared data manifest not found: {prepared}")
    features, targets, data = load_prepared(prepared)
    input_dim = int(data["manifest"]["input_dim"])
    if features.shape[1] != input_dim or targets.shape != (len(features), 3):
        raise ValueError("Prepared feature and target dimensions do not match the manifest")
    splits = data["splits"]
    train_indices = splits["train"]
    validation_indices = splits["validation"]
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("Prepared data must contain nonempty train and validation splits")
    import swanlab
    run_name = f"MLP-ModelSelection-{time.strftime('%Y%m%d-%H%M%S')}-seed{args.seed}"
    swanlab_run = swanlab.init(
        project="unifyimmun",
        workspace=None,
        name=run_name,
        mode="online",
        group="model-selection-mlp",
        tags=["MLP", "stage_MOE_PT", "stage_MOE_consis", "stage_final", "80-20",
              f"input-{input_dim}"],
        job_type="classification",
        description=(
            "Classifier for the best sequential model by sample; "
            "80/20 sequence-group split, soft targets for tied winners; "
            f"{len(features)} samples with {input_dim}-dimensional features."
        ),
        config={
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "dropout": args.dropout,
            "activation": "GELU",
            "normalization": "LayerNorm",
            "lr_scheduler": "CosineAnnealingLR",
            "early_stopping_patience": args.patience,
            "residual_block_dim": 1024,
            "architecture": f"{input_dim}->1024->512->256->128->64->32->3",
            "input_dim": input_dim,
            "prepared_data_dir": str(prepared.resolve()),
            "complete_modalities_only": data["manifest"].get("complete_modalities_only", False),
            "train_fraction": args.train_fraction,
            "validation_fraction": args.validation_fraction,
            "seed": args.seed,
            "labels": {str(label): name for label, name, _ in CLASS_FILES},
        },
        log_dir=str(args.output_dir / "swanlab"),
        resume="never",
    )
    swanlab_info = {
        "mode": "online",
        "project": "unifyimmun",
        "group": "model-selection-mlp",
        "run_name": run_name,
        "run_id": swanlab_run.id,
        "url": swanlab_run.url,
        "prepared_data_dir": str(prepared.resolve()),
        "input_dim": input_dim,
    }
    (args.output_dir / "swanlab.json").write_text(
        json.dumps(swanlab_info, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"SwanLab online: {swanlab_run.url} (run_id={swanlab_run.id})", flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.num_threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
    print(f"Device: {device}; input_dim={input_dim}; classes=3", flush=True)

    swanlab_run.log({
        "data/unique_samples": len(features),
        "data/train_samples": len(train_indices),
        "data/validation_samples": len(validation_indices),
        "data/input_dim": input_dim,
    }, step=0)
    mean, scale = compute_scaler(features, train_indices, batch_size=8192)
    np.savez(args.output_dir / "feature_scaler.npz", mean=mean, scale=scale)
    weights_np = class_weights(targets, train_indices)
    weights = torch.tensor(weights_np, device=device)
    np.savez(args.output_dir / "class_weights.npz", weights=weights_np)

    model = ResidualMLP(input_dim=input_dim, dropout=args.dropout, num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    rng = np.random.default_rng(args.seed)
    best_score = -math.inf
    best_epoch = 0
    bad_epochs = 0
    history: List[dict] = []
    checkpoint_path = args.output_dir / "best_model.pt"
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = rng.permutation(train_indices)
        total_loss = 0.0
        total_seen = 0
        for start in range(0, len(shuffled), args.batch_size):
            batch_indices = shuffled[start:start + args.batch_size]
            x, target = batch_features(features, targets, batch_indices, mean, scale, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            per_item_loss = -(target * weights * F.log_softmax(logits, dim=1)).sum(dim=1)
            loss = per_item_loss.mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_indices)
            total_seen += len(batch_indices)

        scheduler.step()
        train_loss = total_loss / max(total_seen, 1)
        validation = evaluate(
            model, features, targets, validation_indices, mean, scale, weights,
            args.batch_size, device,
        )
        score = validation["soft_accuracy_ties_count_as_fractional_correct"]
        row = {
            "epoch": epoch,
            "train_weighted_soft_cross_entropy": train_loss,
            "validation_weighted_soft_cross_entropy": validation["weighted_soft_cross_entropy"],
            "validation_soft_accuracy": score,
            "validation_argmax_accuracy": validation["argmax_accuracy"],
            "validation_macro_f1": validation["macro_f1_argmax_targets"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        swanlab_run.log({
            "train/weighted_soft_cross_entropy": train_loss,
            "validation/weighted_soft_cross_entropy": validation["weighted_soft_cross_entropy"],
            "validation/soft_accuracy": validation["soft_accuracy_ties_count_as_fractional_correct"],
            "validation/argmax_accuracy": validation["argmax_accuracy"],
            "validation/macro_f1": validation["macro_f1_argmax_targets"],
            "optimization/learning_rate": optimizer.param_groups[0]["lr"],
            "optimization/best_validation_soft_accuracy": max(best_score, score),
        }, step=epoch)

        if score > best_score + args.min_delta:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_dim": input_dim,
                "hidden_dims": [1024, 512, 256, 128, 64, 32],
                "residual_block_dim": 1024,
                "num_classes": 3,
                "class_mapping": {str(label): name for label, name, _ in CLASS_FILES},
                "feature_layout": data["manifest"]["feature_layout"],
                "feature_mean": mean,
                "feature_scale": scale,
                "dropout": args.dropout,
                "best_epoch": best_epoch,
                "best_validation_soft_accuracy": best_score,
                "seed": args.seed,
            }, checkpoint_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}", flush=True)
                break

    with (args.output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]) if history else [])
        if history:
            writer.writeheader()
            writer.writerows(history)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    validation_metrics = evaluate(
        model, features, targets, validation_indices, mean, scale, weights,
        args.batch_size, device,
    )
    write_validation_predictions(
        args.output_dir, prepared, features, targets, validation_indices,
        mean, scale, model, args.batch_size, device,
    )
    run_config = {
        "hyperparameters": {
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "dropout": args.dropout,
            "activation": "GELU",
            "normalization": "LayerNorm",
            "lr_scheduler": "CosineAnnealingLR",
            "early_stopping_patience": args.patience,
            "residual_block_dim": 1024,
            "architecture": f"{input_dim}->1024->512->256->128->64->32->3",
            "loss": "class-weighted soft-label cross entropy",
        },
        "labels": {str(label): name for label, name, _ in CLASS_FILES},
        "device": str(device),
        "input_dim": input_dim,
        "prepared_data_dir": str(prepared.resolve()),
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_soft_accuracy": best_score,
        "train_elapsed_seconds": time.time() - started,
        "data_manifest": data["manifest"],
        "split_sizes": {name: len(values) for name, values in splits.items()},
        "class_weights": weights_np.tolist(),
        "validation_metrics": validation_metrics,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n"
    )
    swanlab_run.log({
        "validation/final_soft_accuracy": validation_metrics["soft_accuracy_ties_count_as_fractional_correct"],
        "validation/final_argmax_accuracy": validation_metrics["argmax_accuracy"],
        "validation/final_macro_f1": validation_metrics["macro_f1_argmax_targets"],
        "training/best_epoch": best_epoch,
    }, step=len(history) + 1)
    swanlab_run.finish()
    print(json.dumps({"validation_metrics": validation_metrics, "metrics_path": str(args.output_dir / 'metrics.json')},
                     ensure_ascii=False, indent=2), flush=True)


def write_validation_predictions(output_dir: Path, prepared: Path, features: np.memmap,
                           targets: np.ndarray, indices: np.ndarray, mean: np.ndarray,
                           scale: np.ndarray, model: nn.Module, batch_size: int,
                           device: torch.device) -> None:
    connection = sqlite3.connect(prepared / "samples.sqlite")
    model.eval()
    path = output_dir / "validation_predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as handle, torch.no_grad():
        columns = ["source", "peptide", "HLA", "TCR", "original_label",
                   "target_stage_MOE_PT", "target_stage_MOE_consis", "target_stage_final",
                   "predicted_class", "prob_stage_MOE_PT", "prob_stage_MOE_consis", "prob_stage_final"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            x, _ = batch_features(features, targets, batch_indices, mean, scale, device)
            probs = torch.softmax(model(x), dim=1).cpu().numpy()
            target_rows = np.asarray(targets[batch_indices], dtype=np.float32)
            cursor = connection.execute(
                f"SELECT feature_index, source, peptide, hla, tcr, original_label FROM samples WHERE feature_index IN ({','.join('?' for _ in batch_indices)}) ORDER BY feature_index",
                [int(x) for x in batch_indices],
            )
            metadata = {int(row[0]): row[1:] for row in cursor}
            for local_index, feature_index in enumerate(batch_indices):
                source, peptide, hla, tcr, original_label = metadata[int(feature_index)]
                writer.writerow({
                    "source": source,
                    "peptide": peptide,
                    "HLA": hla,
                    "TCR": tcr,
                    "original_label": original_label,
                    "target_stage_MOE_PT": f"{target_rows[local_index, 0]:.6f}",
                    "target_stage_MOE_consis": f"{target_rows[local_index, 1]:.6f}",
                    "target_stage_final": f"{target_rows[local_index, 2]:.6f}",
                    "predicted_class": int(probs[local_index].argmax()) + 1,
                    "prob_stage_MOE_PT": f"{probs[local_index, 0]:.8f}",
                    "prob_stage_MOE_consis": f"{probs[local_index, 1]:.8f}",
                    "prob_stage_final": f"{probs[local_index, 2]:.8f}",
                })
    connection.close()


def main() -> int:
    args = parse_args()
    if args.num_threads < 1:
        raise ValueError("num-threads must be positive")
    train(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
