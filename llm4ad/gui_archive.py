from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from llm4ad.base import TextFunctionProgramConverter as tfpc


DEFAULT_ARCHIVE_TOP_K = 32
DEFAULT_SEED_K = 8


def evaluation_signature(evaluation: Any) -> dict[str, Any]:
    signature: dict[str, Any] = {
        "evaluation_class": evaluation.__class__.__name__,
    }

    case_file = getattr(evaluation, "case_file", None)
    if case_file:
        signature["case_file"] = str(case_file)
        signature["case_file_hash"] = _hash_file(case_file)

    input_text = getattr(evaluation, "input_text", None)
    if isinstance(input_text, str):
        signature["input_text_hash"] = _hash_text(input_text)

    for attr in ("timeout_seconds", "penalty_per_missed_task"):
        if hasattr(evaluation, attr):
            signature[attr] = getattr(evaluation, attr)

    return signature


def archive_path(archive_dir: str, signature: dict[str, Any]) -> str:
    task_name = str(signature.get("evaluation_class", "unknown_task"))
    return str(Path(archive_dir) / task_name / "archive.json")


def load_archive_records(
    archive_dir: str | None,
    evaluation: Any,
    limit: int = DEFAULT_SEED_K,
) -> list[dict[str, Any]]:
    if not archive_dir:
        return []

    signature = evaluation_signature(evaluation)
    path = archive_path(archive_dir, signature)
    try:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []

    if payload.get("signature") != signature:
        return []

    records = [
        record for record in payload.get("records", [])
        if record.get("score") is not None and record.get("function")
    ]
    records = sorted(records, key=lambda record: record["score"], reverse=True)
    return records[: max(0, int(limit))]


def update_archive(
    archive_dir: str | None,
    evaluation: Any,
    method: Any,
    log_dir: str | None,
    function: Any,
    program: str = "",
    *,
    sample_order: int | None = None,
    top_k: int = DEFAULT_ARCHIVE_TOP_K,
) -> None:
    if not archive_dir or function is None or function.score is None:
        return

    function_text = str(function)
    if not function_text.strip():
        return

    signature = evaluation_signature(evaluation)
    path = archive_path(archive_dir, signature)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    function_hash = _hash_text(function_text)
    record = {
        "hash": function_hash,
        "function": function_text,
        "program": program,
        "score": function.score,
        "algorithm": getattr(function, "algorithm", ""),
        "source_method": method.__class__.__name__,
        "source_log_dir": log_dir,
        "sample_order": sample_order,
    }

    try:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        payload = {"signature": signature, "records": []}

    if payload.get("signature") != signature:
        payload = {"signature": signature, "records": []}

    by_hash = {
        existing.get("hash"): existing
        for existing in payload.get("records", [])
        if existing.get("hash")
    }
    previous = by_hash.get(function_hash)
    if previous is None or _score_value(record) > _score_value(previous):
        by_hash[function_hash] = record

    records = sorted(by_hash.values(), key=_score_value, reverse=True)
    payload["records"] = records[: max(1, int(top_k))]

    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    os.replace(tmp_path, path)


def warm_start_method_from_archive(
    method: Any,
    evaluation: Any,
    archive_dir: str | None,
    *,
    seed_k: int = DEFAULT_SEED_K,
) -> int:
    records = load_archive_records(archive_dir, evaluation, limit=seed_k)
    if not records:
        return 0

    method_name = method.__class__.__name__
    if method_name in {"EoH", "ReEvo", "MCTS_AHD"}:
        return _warm_start_population_method(method, records)
    if method_name == "HillClimb":
        return _warm_start_hillclimb(method, records)
    return 0


def _warm_start_population_method(method: Any, records: list[dict[str, Any]]) -> int:
    population = getattr(method, "_population", None)
    if population is None or not hasattr(population, "_population"):
        return 0

    added = 0
    seen = {str(func) for func in getattr(population, "_population", [])}
    for record in records:
        func = tfpc.text_to_function(record["function"])
        if func is None:
            continue
        func_text = str(func)
        if func_text in seen:
            continue
        func.score = record["score"]
        func.algorithm = record.get("algorithm") or f"Seeded from {record.get('source_method', 'archive')}"
        func.evaluate_time = 0
        func.sample_time = 0
        population._population.append(func)
        seen.add(func_text)
        added += 1

    pop_size = getattr(population, "_pop_size", None)
    if pop_size and len(population._population) > pop_size:
        population._population = sorted(
            population._population,
            key=lambda item: item.score if item.score is not None else float("-inf"),
            reverse=True,
        )[:pop_size]

    if added:
        method._resume_mode = True
        if hasattr(method, "_tot_sample_nums"):
            method._tot_sample_nums = max(getattr(method, "_tot_sample_nums", 0), added)

    return added


def _warm_start_hillclimb(method: Any, records: list[dict[str, Any]]) -> int:
    record = records[0]
    func = tfpc.text_to_function(record["function"])
    if func is None:
        return 0
    func.score = record["score"]
    func.algorithm = record.get("algorithm") or f"Seeded from {record.get('source_method', 'archive')}"
    func.evaluate_time = 0
    func.sample_time = 0
    method._best_function_found = func
    method._resume_mode = True
    return 1


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hash_file(path: str) -> str | None:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _score_value(record: dict[str, Any]) -> float:
    score = record.get("score")
    if score is None:
        return float("-inf")
    return float(score)
