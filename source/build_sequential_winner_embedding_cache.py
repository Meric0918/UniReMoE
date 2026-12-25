#!/usr/bin/env python3
"""Build ordered residue-embedding caches for the three best-sample CSVs.

Each sample is stored as one flat float16 vector containing, in order,
HLA[L_hla, 960], peptide[L_peptide, 960], and TCR[L_tcr, 768]. The HDF5
sample offsets and segment lengths make each original matrix exactly
recoverable. Empty modalities use a zero-length segment.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "reports/sequential_best_sample_winners_20261126"
DEFAULT_CACHE_ROOT = PROJECT_ROOT / "embedding_cache/plm_stage_MOE"
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR / "ordered_embeddings"
MODELS = (
    ("stage_final", "stage_final_best_samples.csv"),
    ("stage_MOE_consis", "stage_MOE_consis_best_samples.csv"),
    ("stage_MOE_PT", "stage_MOE_PT_best_samples.csv"),
)
SEGMENTS = (
    ("HLA", "hla", 960),
    ("peptide", "peptide", 960),
    ("TCR", "tcr", 768),
)
REQUIRED_COLUMNS = {"peptide", "HLA", "TCR", "label", "probability", "source"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def read_batch(reader: csv.DictReader, batch_size: int) -> List[dict[str, str]]:
    return list(islice(reader, batch_size))


def validate_caches(caches: Mapping[str, object]) -> Dict[str, str]:
    manifests = {entity: cache.manifest for entity, cache in caches.items()}
    for entity, expected_dim in (("hla", 960), ("peptide", 960), ("tcr", 768)):
        manifest = manifests[entity]
        if int(manifest["hidden_dim"]) != expected_dim:
            raise ValueError(
                f"{entity} cache dimension is {manifest['hidden_dim']}, expected {expected_dim}"
            )
    hla_model = manifests["hla"]["model"]
    peptide_model = manifests["peptide"]["model"]
    tcr_model = manifests["tcr"]["model"]
    if hla_model["encoder_class"] != "ESMCResidueEncoder" or peptide_model["encoder_class"] != "ESMCResidueEncoder":
        raise ValueError("HLA and peptide caches must come from ESMCResidueEncoder")
    if hla_model["checkpoint_fingerprint"] != peptide_model["checkpoint_fingerprint"]:
        raise ValueError("HLA and peptide caches use different ESMC checkpoints")
    if tcr_model["encoder_class"] != "TCRBertResidueEncoder":
        raise ValueError("TCR cache must come from TCRBertResidueEncoder")
    return {
        "esmc_checkpoint_fingerprint": hla_model["checkpoint_fingerprint"],
        "tcr_bert_checkpoint_fingerprint": tcr_model["checkpoint_fingerprint"],
    }


def validate_sample(row: Mapping[str, str], path: Path, line: int) -> dict[str, str | int | float]:
    missing = REQUIRED_COLUMNS - row.keys()
    if missing:
        raise ValueError(f"{path}:{line}: missing columns {sorted(missing)}")
    try:
        label_value = float(row["label"])
        probability = float(row["probability"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line}: invalid label or probability") from exc
    if label_value not in (0.0, 1.0) or not math.isfinite(label_value):
        raise ValueError(f"{path}:{line}: label must be 0 or 1")
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"{path}:{line}: probability must be finite and within [0, 1]")
    if not row["source"]:
        raise ValueError(f"{path}:{line}: source is empty")
    return {
        "peptide": row["peptide"],
        "HLA": row["HLA"],
        "TCR": row["TCR"],
        "label": int(label_value),
        "probability": probability,
        "source": row["source"],
    }


def create_hdf5(path: Path, model_name: str, cache_root: Path, fingerprints: Mapping[str, str], batch_size: int):
    handle = h5py.File(path, "w")
    handle.attrs["format"] = "ordered_flat_residue_embedding_v1"
    handle.attrs["model_name"] = model_name
    handle.attrs["segment_order"] = json.dumps([name for name, _, _ in SEGMENTS])
    handle.attrs["segment_dimensions"] = json.dumps([dim for _, _, dim in SEGMENTS])
    handle.attrs["embedding_dtype"] = "float16"
    handle.attrs["embedding_layout"] = (
        "For each sample, row-major flattened HLA, peptide, and TCR matrices are concatenated in that order. "
        "Use offsets and segment_lengths to reconstruct the native matrices."
    )
    handle.attrs["empty_segment_policy"] = "zero-length segment"
    handle.attrs["source_embedding_cache_root"] = str(cache_root)
    handle.attrs["esmc_checkpoint_fingerprint"] = fingerprints["esmc_checkpoint_fingerprint"]
    handle.attrs["tcr_bert_checkpoint_fingerprint"] = fingerprints["tcr_bert_checkpoint_fingerprint"]

    string_dtype = h5py.string_dtype(encoding="utf-8")
    metadata = handle.create_group("metadata")
    sample_chunks = (batch_size,)
    for field in ("peptide", "HLA", "TCR", "source", "model"):
        metadata.create_dataset(field, shape=(0,), maxshape=(None,), dtype=string_dtype, chunks=sample_chunks)
    metadata.create_dataset("label", shape=(0,), maxshape=(None,), dtype=np.uint8, chunks=sample_chunks)
    metadata.create_dataset("probability", shape=(0,), maxshape=(None,), dtype=np.float32, chunks=sample_chunks)
    metadata.create_dataset("sample_index", shape=(0,), maxshape=(None,), dtype=np.uint64, chunks=sample_chunks)

    handle.create_dataset(
        "flat_embeddings", shape=(0,), maxshape=(None,), dtype=np.float16,
        chunks=(1_048_576,), compression="lzf", shuffle=True,
    )
    handle.create_dataset(
        "offsets", data=np.asarray([0], dtype=np.uint64), maxshape=(None,),
        chunks=(max(batch_size + 1, 1024),),
    )
    handle.create_dataset(
        "segment_lengths", shape=(0, len(SEGMENTS)), maxshape=(None, len(SEGMENTS)),
        dtype=np.uint16, chunks=(batch_size, len(SEGMENTS)),
    )
    return handle


def append_batch(handle, model_name: str, batch: Sequence[dict[str, str | int | float]], caches, batch_size: int) -> Tuple[int, int]:
    if not batch:
        return 0, 0
    segment_arrays: Dict[str, np.ndarray] = {}
    segment_lengths = np.zeros((len(batch), len(SEGMENTS)), dtype=np.uint16)

    for segment_index, (field, entity, expected_dim) in enumerate(SEGMENTS):
        cache = caches[entity]
        sample_indices: List[int] = []
        locators = []
        for sample_index, sample in enumerate(batch):
            sequence = str(sample[field])
            if not sequence:
                continue
            locator = cache.resolve(sequence)
            if locator.length > cache.max_length:
                raise ValueError(f"{entity} sequence length exceeds cache maximum")
            sample_indices.append(sample_index)
            locators.append(locator)
            segment_lengths[sample_index, segment_index] = locator.length

        if locators:
            hidden, _ = cache.get_many(locators)
            for local_index, sample_index in enumerate(sample_indices):
                length = int(locators[local_index].length)
                segment_arrays[f"{sample_index}:{segment_index}"] = (
                    hidden[local_index, :length, :expected_dim].reshape(-1).copy()
                )

    sample_blocks = []
    sample_sizes = np.zeros(len(batch), dtype=np.uint64)
    for sample_index in range(len(batch)):
        parts = [
            segment_arrays.get(
                f"{sample_index}:{segment_index}", np.empty((0,), dtype=np.float16)
            )
            for segment_index in range(len(SEGMENTS))
        ]
        block = np.concatenate(parts) if any(part.size for part in parts) else np.empty((0,), dtype=np.float16)
        sample_blocks.append(block)
        sample_sizes[sample_index] = block.size

    flat_batch = np.concatenate(sample_blocks) if any(block.size for block in sample_blocks) else np.empty((0,), dtype=np.float16)
    values = handle["flat_embeddings"]
    offsets = handle["offsets"]
    lengths = handle["segment_lengths"]
    metadata = handle["metadata"]
    previous_samples = metadata["label"].shape[0]
    end_samples = previous_samples + len(batch)
    previous_values = int(offsets[previous_samples])
    end_values = previous_values + flat_batch.size

    values.resize((end_values,))
    if flat_batch.size:
        values[previous_values:end_values] = flat_batch
    lengths.resize((end_samples, len(SEGMENTS)))
    lengths[previous_samples:end_samples] = segment_lengths
    offsets.resize((end_samples + 1,))
    offsets[previous_samples + 1:end_samples + 1] = previous_values + np.cumsum(sample_sizes)

    for field in ("peptide", "HLA", "TCR", "source"):
        dataset = metadata[field]
        dataset.resize((end_samples,))
        dataset[previous_samples:end_samples] = np.asarray([str(sample[field]) for sample in batch], dtype=object)
    model_dataset = metadata["model"]
    model_dataset.resize((end_samples,))
    model_dataset[previous_samples:end_samples] = np.asarray([model_name] * len(batch), dtype=object)
    for field, dtype in (("label", np.uint8), ("probability", np.float32), ("sample_index", np.uint64)):
        dataset = metadata[field]
        dataset.resize((end_samples,))
        if field == "sample_index":
            output = np.arange(previous_samples, end_samples, dtype=dtype)
        else:
            output = np.asarray([sample[field] for sample in batch], dtype=dtype)
        dataset[previous_samples:end_samples] = output

    return len(batch), int(flat_batch.size)


def build_one(model_name: str, input_path: Path, output_path: Path, caches, cache_root: Path, fingerprints: Mapping[str, str], batch_size: int) -> dict:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    rows = 0
    value_count = 0
    try:
        with input_path.open("r", newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(set(reader.fieldnames)):
                raise ValueError(f"{input_path}: expected columns {sorted(REQUIRED_COLUMNS)}")
            with create_hdf5(temporary_path, model_name, cache_root, fingerprints, batch_size) as handle:
                line_number = 2
                while True:
                    raw_batch = read_batch(reader, batch_size)
                    if not raw_batch:
                        break
                    batch = [validate_sample(row, input_path, line_number + i) for i, row in enumerate(raw_batch)]
                    line_number += len(raw_batch)
                    count, values = append_batch(handle, model_name, batch, caches, batch_size)
                    rows += count
                    value_count += values
                    if rows % (batch_size * 250) == 0:
                        print(f"{model_name}: packed {rows:,} samples", flush=True)
                handle.attrs["sample_count"] = rows
                handle.attrs["embedding_value_count"] = value_count
                handle.flush()
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return {
        "input_csv": str(input_path),
        "output_hdf5": str(output_path),
        "sample_count": rows,
        "embedding_value_count": value_count,
        "raw_embedding_bytes": value_count * np.dtype(np.float16).itemsize,
        "file_bytes": output_path.stat().st_size,
    }


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(PROJECT_ROOT / "source"))
    from plm_unified.cache import EmbeddingCache

    dimensions = {"hla": 960, "peptide": 960, "tcr": 768}
    caches = {
        entity: EmbeddingCache(args.cache_root / entity, expected_hidden_dim=dim)
        for entity, dim in dimensions.items()
    }
    outputs = []
    try:
        fingerprints = validate_caches(caches)
        for model_name, filename in MODELS:
            input_path = args.input_dir / filename
            output_path = args.output_dir / f"{model_name}_HLA_peptide_TCR_embeddings.h5"
            result = build_one(
                model_name, input_path, output_path, caches, args.cache_root,
                fingerprints, args.batch_size,
            )
            outputs.append(result)
            print(
                f"{model_name}: {result['sample_count']:,} samples; "
                f"raw={result['raw_embedding_bytes'] / 1024**3:.3f} GiB; "
                f"file={result['file_bytes'] / 1024**3:.3f} GiB -> {output_path}",
                flush=True,
            )
    finally:
        for cache in caches.values():
            cache.close()

    manifest = {
        "format": "ordered_flat_residue_embedding_v1",
        "segment_order": [name for name, _, _ in SEGMENTS],
        "segment_dimensions": {name: dim for name, _, dim in SEGMENTS},
        "dtype": "float16",
        "cache_root": str(args.cache_root),
        **fingerprints,
        "outputs": outputs,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
