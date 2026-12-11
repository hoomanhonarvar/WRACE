#!/usr/bin/env python
"""
Download extra QA datasets and convert them to the SQuAD schema used by lime_inference.py.

Output schema (identical field names to rajpurkar/squad):
    id, title, context, question, answers{text:[...], answer_start:[...]}
plus two extra fields:
    source      : sub-dataset / adversary name (informational)
    distractor  : the injected adversarial sentence (only for squad_addsent / squad_addonesent, else "")

Supported datasets (names are the --datasets values):
    adversarialqa      UCLNLP/adversarial_qa (adversarialQA config; train + validation)
    squad_addsent      Adversarial SQuAD, AddSent    (validation only)
    squad_addonesent   Adversarial SQuAD, AddOneSent (validation only)
    newsqa, triviaqa, hotpotqa, naturalquestions, searchqa     (MRQA in-domain; train + validation)
    bioasq, textbookqa, duorc, race, relationextraction, drop  (MRQA out-of-domain; test split only)

Each dataset is saved as a DatasetDict with datasets.save_to_disk() in <out_root>/<name>,
so it can be loaded offline with load_from_disk(). Optional JSONL copies: --also_jsonl.

Examples:
    python prepare_datasets.py --datasets adversarialqa squad_addsent newsqa hotpotqa \
        --out_root /mnt/disk3/honarvar/WRACE/datasets --val_size 1000 --max_words 300
    python prepare_datasets.py --datasets adversarialqa --train_size 5000 --val_size 1000
"""

import argparse
import json
import os
import random
import re
import statistics

from datasets import Dataset, DatasetDict, load_dataset


# -----------------------------------------------------------------------------
# Registry
# -----------------------------------------------------------------------------

DATASETS = {
    "adversarialqa": {"kind": "adversarialqa"},
    "squad_addsent": {"kind": "squad_adv", "config": "AddSent"},
    "squad_addonesent": {"kind": "squad_adv", "config": "AddOneSent"},
    # MRQA in-domain (train + validation)
    "newsqa": {"kind": "mrqa", "subset": "NewsQA", "val": "validation", "train": "train"},
    "triviaqa": {"kind": "mrqa", "subset": "TriviaQA-web", "val": "validation", "train": "train"},
    "hotpotqa": {"kind": "mrqa", "subset": "HotpotQA", "val": "validation", "train": "train"},
    "naturalquestions": {"kind": "mrqa", "subset": "NaturalQuestionsShort", "val": "validation", "train": "train"},
    "searchqa": {"kind": "mrqa", "subset": "SearchQA", "val": "validation", "train": "train"},
    # MRQA out-of-domain (test split only)
    "bioasq": {"kind": "mrqa", "subset": "BioASQ", "val": "test", "train": None},
    "textbookqa": {"kind": "mrqa", "subset": "TextbookQA", "val": "test", "train": None},
    "duorc": {"kind": "mrqa", "subset": "DuoRC.ParaphraseRC", "val": "test", "train": None},
    "race": {"kind": "mrqa", "subset": "RACE", "val": "test", "train": None},
    "relationextraction": {"kind": "mrqa", "subset": "RelationExtraction", "val": "test", "train": None},
    "drop": {"kind": "mrqa", "subset": "DROP", "val": "test", "train": None},
}

MRQA_REPOS = ["mrqa-workshop/mrqa", "mrqa"]
SQUAD_ADV_REPOS = ["squad_adversarial", "stanfordnlp/squad_adversarial"]
ADVERSARIALQA_REPOS = ["UCLNLP/adversarial_qa", "adversarial_qa"]

MRQA_MARKERS = re.compile(
    r"\[(?:DOC|TLE|PAR|SEP|SENT|TABLE|TR|TD|TH|LI|UL|OL|DD|DL|DT|P)\]", re.IGNORECASE
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def normalize_ws(text):
    return " ".join(str(text).split())


def try_load(repos, *args, **kwargs):
    """Try several repo ids (and trust_remote_code for script-based datasets)."""
    errors = []
    for repo in repos:
        for extra in ({}, {"trust_remote_code": True}):
            try:
                return load_dataset(repo, *args, **kwargs, **extra)
            except Exception as error:  # noqa: BLE001
                errors.append(f"{repo} {extra}: {type(error).__name__}: {str(error)[:200]}")
    raise RuntimeError("Could not load any of " + str(repos) + ":\n  " + "\n  ".join(errors))


def make_row(example_id, title, context, question, texts, starts, source="", distractor=""):
    return {
        "id": str(example_id),
        "title": str(title),
        "context": context,
        "question": question,
        "answers": {"text": list(texts), "answer_start": [int(s) for s in starts]},
        "source": str(source),
        "distractor": distractor,
    }


# -----------------------------------------------------------------------------
# Converters (each returns a list of SQuAD-style rows for one split)
# -----------------------------------------------------------------------------

def rows_adversarialqa(split):
    ds = try_load(ADVERSARIALQA_REPOS, "adversarialQA", split=split)
    rows = []
    for ex in ds:
        meta = ex.get("metadata") or {}
        source = meta.get("model_in_the_loop", "") if isinstance(meta, dict) else ""
        rows.append(make_row(
            ex["id"], ex.get("title", "adversarialqa"), ex["context"], ex["question"],
            ex["answers"]["text"], ex["answers"]["answer_start"], source=source,
        ))
    return rows


def extract_distractor(adv_context, orig_context):
    """Text present in the adversarial context but not in the original SQuAD context."""
    if orig_context and orig_context in adv_context:
        index = adv_context.find(orig_context)
        extra = adv_context[:index] + " " + adv_context[index + len(orig_context):]
        return normalize_ws(extra)
    return ""


def rows_squad_adv(config):
    ds = try_load(SQUAD_ADV_REPOS, config, split="validation")
    original = load_dataset("rajpurkar/squad", split="validation")
    original_context = {ex["id"]: ex["context"] for ex in original}
    rows = []
    for ex in ds:
        base_id = ex["id"].split("-")[0]
        distractor = extract_distractor(ex["context"], original_context.get(base_id, ""))
        rows.append(make_row(
            ex["id"], ex.get("title", "squad_adversarial"), ex["context"], ex["question"],
            ex["answers"]["text"], ex["answers"]["answer_start"],
            source=config, distractor=distractor,
        ))
    return rows


_MRQA_CACHE = {}


def load_mrqa_split(split):
    if split not in _MRQA_CACHE:
        _MRQA_CACHE[split] = try_load(MRQA_REPOS, split=split)
    return _MRQA_CACHE[split]


def rows_mrqa(split, subset):
    ds = load_mrqa_split(split)
    ds = ds.filter(lambda ex: ex["subset"] == subset)
    rows = []
    for ex in ds:
        # Remove MRQA structure markers and collapse whitespace; offsets are recomputed below.
        context = normalize_ws(MRQA_MARKERS.sub(" ", ex["context"]))
        texts, starts = [], []
        for text in dict.fromkeys(normalize_ws(t) for t in ex["detected_answers"]["text"] if str(t).strip()):
            position = context.find(text)
            if position >= 0:
                texts.append(text)
                starts.append(position)
        rows.append(make_row(
            ex["qid"], subset, context, normalize_ws(ex["question"]), texts, starts, source=subset,
        ))
    return rows


# -----------------------------------------------------------------------------
# Filtering / sampling / saving
# -----------------------------------------------------------------------------

def finalize(rows, size, seed, min_words, max_words):
    total = len(rows)
    unique = {}
    for row in rows:
        unique.setdefault(row["id"], row)
    kept = [
        row for row in unique.values()
        if min_words <= len(row["context"].split()) <= max_words
        and row["question"].strip() and row["answers"]["text"]
    ]
    kept.sort(key=lambda row: row["id"])
    random.Random(seed).shuffle(kept)
    if size > 0:
        kept = kept[:size]
    return kept, total


def describe(name, split, rows, total_before):
    if not rows:
        return {"split": split, "examples": 0, "before_filter": total_before}
    words = [len(row["context"].split()) for row in rows]
    info = {
        "split": split, "examples": len(rows), "before_filter": total_before,
        "mean_context_words": round(statistics.mean(words), 1),
        "max_context_words": max(words),
        "mean_answers_per_question": round(statistics.mean(len(r["answers"]["text"]) for r in rows), 2),
        "distractor_coverage": round(sum(bool(r["distractor"]) for r in rows) / len(rows), 3),
        "unique_contexts": len({r["context"] for r in rows}),
    }
    print(f"[{name}/{split}] " + " | ".join(f"{k}={v}" for k, v in info.items()), flush=True)
    return info


def build_dataset(name, spec, args):
    plan = {}  # output split -> (builder, size)
    kind = spec["kind"]
    if kind == "adversarialqa":
        plan["validation"] = (lambda: rows_adversarialqa("validation"), args.val_size)
        if args.train_size > 0:
            plan["train"] = (lambda: rows_adversarialqa("train"), args.train_size)
    elif kind == "squad_adv":
        plan["validation"] = (lambda: rows_squad_adv(spec["config"]), args.val_size)
    elif kind == "mrqa":
        plan["validation"] = (lambda: rows_mrqa(spec["val"], spec["subset"]), args.val_size)
        if args.train_size > 0 and spec["train"]:
            plan["train"] = (lambda: rows_mrqa(spec["train"], spec["subset"]), args.train_size)
        elif args.train_size > 0:
            print(f"[{name}] no train split available (test-only dataset); skipping train.", flush=True)

    splits, summary = {}, {}
    for split, (builder, size) in plan.items():
        rows, total = finalize(builder(), size, args.seed, args.min_words, args.max_words)
        summary[split] = describe(name, split, rows, total)
        if rows:
            splits[split] = Dataset.from_list(rows)
    return DatasetDict(splits), summary


def save_dataset(name, dataset_dict, out_root, also_jsonl):
    path = os.path.join(out_root, name)
    os.makedirs(path, exist_ok=True)
    dataset_dict.save_to_disk(path)
    if also_jsonl:
        for split, ds in dataset_dict.items():
            with open(os.path.join(path, f"{split}.source.jsonl"), "w", encoding="utf-8") as file:
                for row in ds:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {name} -> {path}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description="Download QA datasets and convert them to SQuAD format.")
    parser.add_argument("--datasets", nargs="+", default=["adversarialqa"],
                        help=f"Names or 'all'. Available: {', '.join(DATASETS)}")
    parser.add_argument("--out_root", default="/mnt/disk3/honarvar/WRACE/datasets")
    parser.add_argument("--val_size", type=int, default=1000, help="Max validation examples (0 = keep all).")
    parser.add_argument("--train_size", type=int, default=0, help="Max train examples (0 = no train split).")
    parser.add_argument("--min_words", type=int, default=30)
    parser.add_argument("--max_words", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--also_jsonl", action="store_true")
    args = parser.parse_args()

    names = list(DATASETS) if args.datasets == ["all"] else args.datasets
    unknown = [name for name in names if name not in DATASETS]
    if unknown:
        parser.error(f"Unknown datasets: {unknown}. Available: {list(DATASETS)}")

    os.makedirs(args.out_root, exist_ok=True)
    report, failures = {}, {}
    for name in names:
        print(f"\n{'=' * 80}\n{name}\n{'=' * 80}", flush=True)
        try:
            dataset_dict, summary = build_dataset(name, DATASETS[name], args)
            if not dataset_dict:
                raise RuntimeError("No examples left after filtering.")
            report[name] = {"path": save_dataset(name, dataset_dict, args.out_root, args.also_jsonl),
                            "splits": summary}
        except Exception as error:  # noqa: BLE001
            failures[name] = f"{type(error).__name__}: {error}"
            print(f"[failed] {name}: {failures[name]}", flush=True)

    with open(os.path.join(args.out_root, "prepare_summary.json"), "w", encoding="utf-8") as file:
        json.dump({"args": vars(args), "datasets": report, "failures": failures},
                  file, ensure_ascii=False, indent=2)
    print(f"\nDone. OK: {list(report)} | failed: {list(failures)}")


if __name__ == "__main__":
    main()