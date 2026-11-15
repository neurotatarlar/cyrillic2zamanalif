"""Read the two Label Studio exports used by the training notebook."""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np


ORIGIN_FIELDS = {"N": "native_zamanalif", "RL": "loanword_zamanalif"}


def parse_task(task):
    data = task.get("data") or {}
    word = str(data.get("cyrl_word") or "").strip()
    if not word:
        return None

    annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    annotations.sort(key=lambda a: a.get("updated_at") or "", reverse=True)
    for annotation in annotations:
        for result in annotation.get("result") or []:
            name = result.get("from_name")
            value = result.get("value") or {}
            if name == "corrected_zamanalif":
                target = next(
                    (str(x).strip() for x in value.get("text", []) if str(x).strip()),
                    "",
                )
                kind = "word"
            elif name == "reviewed_origin":
                choice = next(iter(value.get("choices") or []), None)
                target = str(data.get(ORIGIN_FIELDS.get(choice, "")) or "").strip()
                kind = "context"
            else:
                continue
            if target:
                return {
                    "word": word,
                    "target": target,
                    "context": str(data.get("sentence") or "").strip()
                    if kind == "context"
                    else "",
                    "kind": kind,
                    "task_id": task.get("id"),
                    "sample_id": (task.get("meta") or {}).get("sample_id"),
                    "annotation_id": annotation.get("id"),
                    "updated_at": annotation.get("updated_at")
                    or task.get("updated_at")
                    or "",
                }
    return None


def load_exports(paths):
    rows = []
    stats = Counter()
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            tasks = json.load(handle)
        if isinstance(tasks, dict):
            tasks = tasks.get("tasks", [tasks])
        if not isinstance(tasks, list):
            raise ValueError(f"Expected a Label Studio task list in {path}")
        for task in tasks:
            stats["total"] += 1
            row = parse_task(task)
            if row is None:
                stats["skipped"] += 1
            else:
                row["source_file"] = str(path)
                rows.append(row)
                stats["loaded"] += 1
                stats[row["kind"]] += 1
    return rows, dict(stats)


def load_folder(folder):
    folder = Path(folder).expanduser()
    files = (
        sorted(path for path in folder.rglob("*.json") if path.is_file())
        if folder.is_dir()
        else []
    )
    if not files:
        raise FileNotFoundError(
            f"В папке {folder} не найдены JSON-экспорты Label Studio"
        )
    rows, stats = load_exports(files)
    return rows, stats, files


def split_examples(rows, valid_fraction=0.15, seed=42):
    if not 0 < valid_fraction < 1:
        raise ValueError("valid_fraction must be between 0 and 1")
    groups = {}
    for row in rows:
        if row["kind"] == "context":
            key = (
                "context",
                row.get("sample_id") or row.get("context") or row.get("task_id"),
            )
        else:
            key = ("word", row["word"].casefold())
        groups.setdefault(key, []).append(row)
    keys_by_kind = {
        kind: [key for key in groups if key[0] == kind] for kind in ("word", "context")
    }
    rng = random.Random(seed)
    valid_keys = set()
    for keys in keys_by_kind.values():
        rng.shuffle(keys)
        if len(keys) > 1:
            count = max(1, round(len(keys) * valid_fraction))
            valid_keys.update(keys[: min(count, len(keys) - 1)])
    train = [
        row for key, items in groups.items() if key not in valid_keys for row in items
    ]
    valid = [row for key, items in groups.items() if key in valid_keys for row in items]
    return train, valid


def model_input(row):
    text = f"сүз: {row['word']}"
    context = row.get("context", "").strip()
    return f"{text}\nконтекст: {context}" if context else text


def resolve_latest(rows):
    """Keep the newest annotation per model input; report differing older answers."""
    groups = {}
    for row in rows:
        groups.setdefault(model_input(row), []).append(row)
    kept = []
    conflicts = []
    for items in groups.values():
        winner = max(
            items,
            key=lambda r: (r.get("updated_at") or "", r.get("annotation_id") or 0),
        )
        kept.append(winner)
        for row in items:
            if row is not winner and row["target"] != winner["target"]:
                conflicts.append(
                    {
                        **row,
                        "kept_target": winner["target"],
                        "kept_updated_at": winner.get("updated_at", ""),
                    }
                )
    return kept, conflicts


def sanitize_generated_ids(ids, pad_token_id):
    """Replace Trainer's -100 sequence padding before tokenizer decoding."""
    return np.where(np.asarray(ids) == -100, pad_token_id, ids)
