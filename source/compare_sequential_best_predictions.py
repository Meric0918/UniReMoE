#!/usr/bin/env python3
"""Select the label-aware best probability for each sample across three checkpoints."""

from __future__ import annotations

import argparse
import csv
import math
import sqlite3
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRS = {
    "stage_MOE_PT": PROJECT_ROOT
    / "reports/stage_MOE_PT/sequential_seed42_benchmarks_20261105",
    "stage_MOE_consis": PROJECT_ROOT
    / "trained_model/PLM_Stage_MOE_consis/seed_42/sequential_20261106_152222/benchmarks_20261108_182931",
    "stage_final": PROJECT_ROOT
    / "reports/stage_final/sequential_20261110_160519_benchmarks_20261114",
}
MODEL_COLUMNS = {
    "stage_MOE_PT": ("score_moe_pt", "raw_moe_pt"),
    "stage_MOE_consis": ("score_moe_consis", "raw_moe_consis"),
    "stage_final": ("score_stage_final", "raw_stage_final"),
}
OUTPUT_COLUMNS = ["peptide", "HLA", "TCR", "label", "probability", "model"]
EXPECTED_TEST_SET_COUNT = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "For each benchmark CSV, align samples from the three sequential "
            "model outputs and select the probability best matching its label."
        )
    )
    parser.add_argument("--stage-moe-pt-dir", type=Path, default=MODEL_DIRS["stage_MOE_PT"])
    parser.add_argument(
        "--stage-moe-consis-dir", type=Path, default=MODEL_DIRS["stage_MOE_consis"]
    )
    parser.add_argument("--stage-final-dir", type=Path, default=MODEL_DIRS["stage_final"])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports/sequential_best_sample_winners_20261126",
    )
    return parser.parse_args()


def normalize_source_row(value: Optional[str], path: Path, line_number: int) -> str:
    if value is None or not value.strip():
        raise ValueError(f"{path}:{line_number}: source_row is empty")
    raw = value.strip()
    try:
        number = Decimal(raw)
        if number.is_finite():
            return format(number.normalize(), "f")
    except InvalidOperation:
        pass
    return raw


def parse_label(value: Optional[str], path: Path, line_number: int) -> int:
    if value is None or not value.strip():
        raise ValueError(f"{path}:{line_number}: label is empty")
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{path}:{line_number}: invalid label {value!r}") from exc
    if not math.isfinite(number) or number not in (0.0, 1.0):
        raise ValueError(f"{path}:{line_number}: expected binary label 0/1, got {value!r}")
    return int(number)


def parse_probability(value: Optional[str], path: Path, line_number: int) -> Tuple[float, str]:
    if value is None or not value.strip():
        raise ValueError(f"{path}:{line_number}: probability is empty")
    raw = value.strip()
    try:
        probability = float(raw)
    except ValueError as exc:
        raise ValueError(f"{path}:{line_number}: invalid probability {value!r}") from exc
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"{path}:{line_number}: probability outside [0, 1]: {value!r}")
    return probability, raw


def required_headers(reader: csv.DictReader, path: Path) -> Mapping[str, str]:
    if not reader.fieldnames:
        raise ValueError(f"{path}: CSV has no header")
    headers = {name.strip().lower(): name for name in reader.fieldnames if name}
    required = {"source_row", "peptide", "hla", "tcr", "label", "probability"}
    missing = sorted(required - headers.keys())
    if missing:
        raise ValueError(f"{path}: missing required columns: {', '.join(missing)}")
    return headers


def prediction_rows(path: Path) -> Iterator[Tuple[str, str, str, str, int, float, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        headers = required_headers(reader, path)
        for line_number, row in enumerate(reader, start=2):
            key = normalize_source_row(row.get(headers["source_row"]), path, line_number)
            label = parse_label(row.get(headers["label"]), path, line_number)
            score, raw_score = parse_probability(row.get(headers["probability"]), path, line_number)
            yield (
                key,
                row.get(headers["peptide"]) or "",
                row.get(headers["hla"]) or "",
                row.get(headers["tcr"]) or "",
                label,
                score,
                raw_score,
            )


def discover_test_sets(input_dirs: Mapping[str, Path]) -> List[str]:
    file_sets: Dict[str, set[str]] = {}
    for model, directory in input_dirs.items():
        if not directory.is_dir():
            raise FileNotFoundError(f"{model} prediction directory not found: {directory}")
        file_sets[model] = {path.name for path in directory.glob("*_predictions.csv")}
        if not file_sets[model]:
            raise FileNotFoundError(f"No *_predictions.csv files found in {directory}")

    reference_model = next(iter(input_dirs))
    reference = file_sets[reference_model]
    for model, names in file_sets.items():
        if names != reference:
            missing = sorted(reference - names)
            extra = sorted(names - reference)
            raise ValueError(
                f"Prediction file set differs for {model}; missing={missing}, extra={extra}"
            )
    if len(reference) != EXPECTED_TEST_SET_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_TEST_SET_COUNT} test sets, found {len(reference)}: "
            f"{sorted(reference)}"
        )
    return sorted(reference)


def create_database() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.execute(
        """
        CREATE TABLE predictions (
            sample_key TEXT PRIMARY KEY,
            source_order INTEGER NOT NULL UNIQUE,
            peptide TEXT NOT NULL,
            hla TEXT NOT NULL,
            tcr TEXT NOT NULL,
            label INTEGER NOT NULL,
            score_moe_pt REAL NOT NULL,
            raw_moe_pt TEXT NOT NULL,
            score_moe_consis REAL,
            raw_moe_consis TEXT,
            score_stage_final REAL,
            raw_stage_final TEXT
        )
        """
    )
    connection.execute(
        "CREATE TABLE seen_keys (model TEXT NOT NULL, sample_key TEXT NOT NULL, PRIMARY KEY(model, sample_key))"
    )
    return connection


def load_model_csv(
    connection: sqlite3.Connection,
    model: str,
    path: Path,
    is_reference: bool,
) -> int:
    score_column, raw_column = MODEL_COLUMNS[model]
    count = 0
    for key, peptide, hla, tcr, label, score, raw_score in prediction_rows(path):
        try:
            connection.execute("INSERT INTO seen_keys(model, sample_key) VALUES (?, ?)", (model, key))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"{path}: duplicate source_row {key!r}") from exc

        if is_reference:
            try:
                connection.execute(
                    """
                    INSERT INTO predictions (
                        sample_key, source_order, peptide, hla, tcr, label,
                        score_moe_pt, raw_moe_pt
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (key, count, peptide, hla, tcr, label, score, raw_score),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"{path}: duplicate sample key {key!r}") from exc
        else:
            cursor = connection.execute(
                f"""UPDATE predictions
                    SET {score_column} = ?, {raw_column} = ?
                    WHERE sample_key = ? AND peptide = ? AND hla = ? AND tcr = ? AND label = ?""",
                (score, raw_score, key, peptide, hla, tcr, label),
            )
            if cursor.rowcount != 1:
                exists = connection.execute(
                    "SELECT 1 FROM predictions WHERE sample_key = ?", (key,)
                ).fetchone()
                if exists:
                    raise ValueError(
                        f"{path}: sample {key!r} has mismatched peptide/HLA/TCR/label"
                    )
                raise ValueError(f"{path}: sample row {key!r} is absent from reference CSV")
        count += 1

    if is_reference:
        connection.commit()
    else:
        expected = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        if count != expected:
            raise ValueError(f"{path}: found {count} samples; reference has {expected}")
        connection.commit()
    return count


def write_winners(connection: sqlite3.Connection, output_path: Path) -> Tuple[int, Dict[str, int], int]:
    model_names = list(MODEL_COLUMNS)
    score_columns = [MODEL_COLUMNS[name][0] for name in model_names]
    raw_columns = [MODEL_COLUMNS[name][1] for name in model_names]
    query = (
        "SELECT peptide, hla, tcr, label, "
        + ", ".join(score_columns + raw_columns)
        + " FROM predictions ORDER BY source_order"
    )
    wins = {name: 0 for name in model_names}
    tie_rows = 0
    row_count = 0
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with temporary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(OUTPUT_COLUMNS)
            for row in connection.execute(query):
                peptide, hla, tcr, label = row[:4]
                scores = row[4:7]
                raw_scores = row[7:10]
                best_score = min(scores) if label == 0 else max(scores)
                winner_indices = [i for i, score in enumerate(scores) if score == best_score]
                if len(winner_indices) > 1:
                    tie_rows += 1
                winners = [model_names[i] for i in winner_indices]
                for name in winners:
                    wins[name] += 1
                selected_probability = raw_scores[winner_indices[0]]
                writer.writerow(
                    [peptide, hla, tcr, label, selected_probability, "|".join(winners)]
                )
                row_count += 1
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return row_count, wins, tie_rows


def write_model_rollups(output_dir: Path, test_filenames: List[str]) -> Dict[str, int]:
    """Combine per-test-set winners into one CSV per model, retaining ties."""
    targets = {
        model: output_dir / f"{model}_best_samples.csv" for model in MODEL_COLUMNS
    }
    temporary_paths = {
        model: target.with_suffix(target.suffix + ".tmp")
        for model, target in targets.items()
    }
    handles = {}
    writers = {}
    row_counts = {model: 0 for model in MODEL_COLUMNS}
    try:
        for model, temporary_path in temporary_paths.items():
            handles[model] = temporary_path.open("w", newline="", encoding="utf-8")
            writers[model] = csv.DictWriter(
                handles[model],
                fieldnames=["peptide", "HLA", "TCR", "label", "probability", "source"],
            )
            writers[model].writeheader()

        for filename in test_filenames:
            input_path = output_dir / (
                filename.removesuffix("_predictions.csv") + "_best_model.csv"
            )
            stem = input_path.name.removesuffix("_best_model.csv")
            task, separator, split = stem.partition("_")
            if not separator or task.lower() not in {"ph", "pt", "pht"}:
                raise ValueError(f"Cannot derive dataset source from {input_path.name}")
            source = f"{task.upper()}/{split}"
            with input_path.open("r", newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                required = {"peptide", "HLA", "TCR", "label", "probability", "model"}
                missing = required - set(reader.fieldnames or [])
                if missing:
                    raise ValueError(
                        f"{input_path}: missing columns: {', '.join(sorted(missing))}"
                    )
                for row in reader:
                    winners = row["model"].split("|")
                    if not winners or any(model not in writers for model in winners):
                        raise ValueError(
                            f"{input_path}: unknown winning model {row['model']!r}"
                        )
                    output_row = {
                        "peptide": row["peptide"],
                        "HLA": row["HLA"],
                        "TCR": row["TCR"],
                        "label": row["label"],
                        "probability": row["probability"],
                        "source": source,
                    }
                    for model in winners:
                        writers[model].writerow(output_row)
                        row_counts[model] += 1

        for handle in handles.values():
            handle.close()
        handles.clear()
        for model, target in targets.items():
            temporary_paths[model].replace(target)
    except Exception:
        for handle in handles.values():
            handle.close()
        for temporary_path in temporary_paths.values():
            temporary_path.unlink(missing_ok=True)
        raise
    return row_counts

def main() -> int:
    args = parse_args()
    input_dirs = {
        "stage_MOE_PT": args.stage_moe_pt_dir,
        "stage_MOE_consis": args.stage_moe_consis_dir,
        "stage_final": args.stage_final_dir,
    }
    test_sets = discover_test_sets(input_dirs)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for filename in test_sets:
        connection = create_database()
        try:
            counts = {}
            for index, model in enumerate(input_dirs):
                counts[model] = load_model_csv(
                    connection,
                    model,
                    input_dirs[model] / filename,
                    is_reference=(index == 0),
                )
            if len(set(counts.values())) != 1:
                raise ValueError(f"Sample counts differ for {filename}: {counts}")
            output_name = filename.removesuffix("_predictions.csv") + "_best_model.csv"
            output_path = args.output_dir / output_name
            rows, wins, ties = write_winners(connection, output_path)
            print(
                f"{filename}: {rows:,} samples -> {output_path}; "
                f"wins={wins}; tied samples={ties:,}"
            )
        finally:
            connection.close()

    rollup_counts = write_model_rollups(args.output_dir, test_sets)
    for model, count in rollup_counts.items():
        print(f"{model}_best_samples.csv: {count:,} rows (ties included)")
    print(f"Processed {len(test_sets)} test sets. Output directory: {args.output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
