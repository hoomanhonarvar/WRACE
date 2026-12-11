#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
WRACE feature extraction for the existing LIME JSONL files (Gemma, Qwen, ...).

Only one argument is normally needed: --model-name (the folder name of the model under
<base-dir>, e.g. gemma3-1b, qwen25-05b, qwen3-06b). From it the script derives

    train JSONL : <base-dir>/<model-name>/lime_scores/train.jsonl
    test  JSONL : <base-dir>/<model-name>/lime_scores/validation.jsonl
    cache dir   : <base-dir>/<model-name>/feature_cache
    model path  : <models-dir>/<model-name>
    chat format : gemma -> content=[{"type":"text",...}], qwen -> content="..."
                  (inferred from the name; override with --model-type)

Every derived value can be overridden explicitly (--train-jsonl, --test-jsonl, --cache-dir,
--model, --model-type), e.g. to extract features for another dataset.

This script is compatible with the current wrace.py and train.py:
- It does not require model_input or output_token_ids in the source JSONL.
- It reconstructs model_input using the prompt template used by the LIME run.
- It recovers answer token IDs from the stored model_output using the tokenizer;
  it does not run generation again.
- It validates that the recovered continuation tokens decode to model_output.
- It then extracts the cached WRACE features with eager attention.
- It writes the exact shard fields expected by train.py's Split class.

IMPORTANT: the prompt built here must be identical to the one used in the LIME run
(lime_inference.py). For Qwen3 this includes --enable-thinking: use the same value that was
used for LIME. With the default (auto) thinking is switched off for Qwen3 models only and
nothing is passed for any other model.

Examples (physical GPU 5):
    CUDA_VISIBLE_DEVICES=5 python extract_features.py --model-name gemma3-1b
    CUDA_VISIBLE_DEVICES=5 python extract_features.py --model-name qwen25-05b
    CUDA_VISIBLE_DEVICES=5 python extract_features.py --model-name qwen3-06b
    # quick test on 20 records into a separate cache:
    CUDA_VISIBLE_DEVICES=5 python extract_features.py --model-name qwen3-06b --limit 20 \
        --cache-dir /mnt/disk3/honarvar/WRACE/qwen3-06b/feature_cache_test
    # another dataset, test split only (zero-shot transfer):
    CUDA_VISIBLE_DEVICES=5 python extract_features.py --model-name gemma3-1b --splits test \
        --test-jsonl /mnt/disk3/honarvar/WRACE/gemma3-1b/squad_addsent/lime_scores/validation.jsonl \
        --cache-dir  /mnt/disk3/honarvar/WRACE/gemma3-1b/squad_addsent/feature_cache

No generation model is loaded. The feature stage uses eager attention,
as required by wrace.py.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from wrace import LMLimeWrapper as FeatureWrapper
except ImportError:  # older wrace.py without the generic class name
    from wrace import GemmaLimeWrapper as FeatureWrapper


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_BASE_DIR = "/mnt/disk3/honarvar/WRACE"
DEFAULT_MODELS_DIR = "/mnt/disk3/honarvar/models"

DEFAULT_SHARD_SIZE = 500
DEFAULT_SELECTED_LAYERS = "-4,-1"
DEFAULT_ATTENTION_LAYERS = 4


# ---------------------------------------------------------------------------
# Prompt construction -- must match lime_inference.py
# ---------------------------------------------------------------------------

def create_prompt(context, question, fmt="qwen"):
    text = f"""
Read the context carefully.

Answer the question in one short sentence.
Use only information from the context.

Context:
{context}

Question:
{question}

Answer:
"""
    if fmt == "gemma":
        return [{"role": "user", "content": [{"type": "text", "text": text}]}]
    return [{"role": "user", "content": text}]


def render_prompt(tokenizer, context, question, fmt="qwen", enable_thinking=None):
    normalized_context = " ".join(str(context).split())
    messages = create_prompt(normalized_context, question, fmt)
    kwargs = {}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {error}"
                ) from error
    return records


def write_jsonl_record(file, record):
    file.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_dtype(name, device):
    if name == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if device.type == "cuda":
            return torch.float16
        return torch.float32

    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def parse_layers(value):
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def normalize_answer(text):
    return " ".join(str(text).strip().split())


def record_targets(record):
    record_id = str(record.get("id", "unknown"))
    importance = record.get("lime_importance")

    if not isinstance(importance, list) or not importance:
        raise ValueError(f"Record {record_id}: lime_importance is empty or invalid.")

    try:
        ordered = sorted(importance, key=lambda item: int(item["index"]))
        indices = [int(item["index"]) for item in ordered]
        targets = [float(item["weight"]) for item in ordered]
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"Record {record_id}: malformed lime_importance: {error}"
        ) from error

    if indices != list(range(len(ordered))):
        raise ValueError(
            f"Record {record_id}: LIME indices must be contiguous from 0; "
            f"got {indices[:20]}."
        )

    words = record.get("context_words")
    if not isinstance(words, list) or not words:
        raise ValueError(f"Record {record_id}: context_words is empty or invalid.")

    if len(words) != len(targets):
        raise ValueError(
            f"Record {record_id}: {len(words)} context words but "
            f"{len(targets)} LIME weights."
        )

    for index, (word, item) in enumerate(zip(words, ordered)):
        lime_word = item.get("word")
        if lime_word is not None and str(lime_word) != word:
            raise ValueError(
                f"Record {record_id}: context_words[{index}]={word!r} does not "
                f"match lime_importance[{index}].word={lime_word!r}."
            )

    return torch.tensor(targets, dtype=torch.float32)


def load_completed_ids(split_dir):
    """Load completed IDs and remove empty shards left by an earlier failed run."""
    completed = set()
    for path in sorted(split_dir.glob("shard_*.pt")):
        try:
            shard = torch.load(path, map_location="cpu", weights_only=True)
            ids = shard.get("ids", [])
            if shard.get("empty", False) or not ids:
                path.unlink()
                print(f"[cleanup] removed empty shard: {path}")
            else:
                completed.update(str(item) for item in ids)
        except Exception as error:
            print(f"[warning] Could not read existing shard {path}: {error}")
    return completed


# ---------------------------------------------------------------------------
# Recover answer token IDs from the stored LIME answer
# ---------------------------------------------------------------------------

def encode_stored_answer(tokenizer, model_input, model_output, record_id):
    """Recover continuation IDs without asking the model to generate again.

    Tokenize prompt+answer as one string and accept only a tokenization whose
    prefix is exactly the prompt tokenization. This is important because
    tokenizing the answer in isolation can change tokens at the prompt boundary.
    """
    if not isinstance(model_input, str) or not model_input:
        raise ValueError(f"Record {record_id}: model_input is empty.")
    if not isinstance(model_output, str) or not model_output.strip():
        raise ValueError(f"Record {record_id}: model_output is empty.")

    prompt_ids = tokenizer(
        model_input,
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]
    if hasattr(prompt_ids, "tolist"):
        prompt_ids = prompt_ids.tolist()
    if prompt_ids and isinstance(prompt_ids[0], list):
        prompt_ids = prompt_ids[0]

    answer = model_output.strip()
    # The prompt template already ends in a newline after "Answer:". Still,
    # test common boundary forms because historical LIME writers may have
    # normalized the decoded answer differently.
    candidates = [answer, " " + answer, "\n" + answer, "\n\n" + answer]
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        full_ids = tokenizer(
            model_input + candidate,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        if hasattr(full_ids, "tolist"):
            full_ids = full_ids.tolist()
        if full_ids and isinstance(full_ids[0], list):
            full_ids = full_ids[0]

        if len(full_ids) <= len(prompt_ids) or full_ids[:len(prompt_ids)] != prompt_ids:
            continue

        answer_ids = [int(token_id) for token_id in full_ids[len(prompt_ids):]]
        decoded = tokenizer.decode(
            answer_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        if normalize_answer(decoded) == normalize_answer(answer):
            return answer_ids

    raise ValueError(
        f"Record {record_id}: could not recover answer token IDs from model_output "
        "while preserving the exact prompt-token prefix. This sample was skipped "
        "rather than using potentially misaligned tokens."
    )


def prepare_split_jsonl(
    split_name,
    source_path,
    prepared_path,
    completed_ids,
    tokenizer,
    args,
):
    records = load_jsonl(source_path)
    if args.limit > 0:
        records = records[:args.limit]

    pending = [
        record for record in records
        if str(record.get("id", "")) not in completed_ids
    ]

    print(
        f"[{split_name}] {len(records):,} records | "
        f"{len(completed_ids):,} already cached | "
        f"{len(pending):,} need preparation"
    )

    failed = {}
    prepared_count = 0

    with open(prepared_path, "w", encoding="utf-8") as output_file:
        for record in tqdm(pending, desc=f"{split_name}-prepare"):
            record_id = str(record.get("id", "unknown"))
            try:
                context = record["context"]
                question = record["question"]
                model_input = render_prompt(
                    tokenizer, context, question,
                    fmt=args.prompt_format,
                    enable_thinking=args.enable_thinking_value,
                )
                answer_ids = encode_stored_answer(
                    tokenizer,
                    model_input,
                    record.get("model_output", ""),
                    record_id,
                )
                item = dict(record)
                item["model_input"] = model_input
                item["output_token_ids"] = answer_ids
                write_jsonl_record(output_file, item)
                prepared_count += 1
            except Exception as error:
                failed[record_id] = f"{type(error).__name__}: {error}"
                print(f"\n[{split_name}] preparation failed for id={record_id}: {failed[record_id]}")
            output_file.flush()

    return prepared_count, failed


# ---------------------------------------------------------------------------
# Feature-cache writing
# ---------------------------------------------------------------------------

def save_shard(split_dir, shard_index, examples, selected_layers):
    if not examples:
        return

    lengths = torch.tensor(
        [item["word_states"].shape[0] for item in examples],
        dtype=torch.long,
    )

    payload = {
        "ids": [item["id"] for item in examples],
        "words": [item["words"] for item in examples],
        "lengths": lengths,
        "word_states": torch.cat(
            [item["word_states"] for item in examples], dim=0
        ).to(torch.float16).cpu(),
        "answer_mean": torch.stack(
            [item["answer_mean"] for item in examples], dim=0
        ).to(torch.float16).cpu(),
        "extras": torch.cat(
            [item["extras"] for item in examples], dim=0
        ).to(torch.float32).cpu(),
        "targets": torch.cat(
            [item["targets"] for item in examples], dim=0
        ).to(torch.float32).cpu(),
        "extra_names": examples[0]["extra_names"],
        "selected_layers": list(selected_layers),
    }

    path = split_dir / f"shard_{shard_index:06d}.pt"
    torch.save(payload, path)
    print(
        f"[save] {path.name}: {len(examples):,} examples, "
        f"{int(lengths.sum()):,} words"
    )


def extract_split_features(
    split_name,
    prepared_path,
    split_dir,
    wrapper,
    args,
    selected_layers,
    initial_failed,
):
    split_dir.mkdir(parents=True, exist_ok=True)
    failed = dict(initial_failed)
    pending_shard = []
    shard_index = max(
        [
            int(path.stem.split("_")[-1])
            for path in split_dir.glob("shard_*.pt")
            if path.stem.split("_")[-1].isdigit()
        ] or [-1]
    ) + 1

    records = load_jsonl(prepared_path)
    print(
        f"[{split_name}] extracting features for {len(records):,} prepared records "
        f"(feature batch size={args.feature_batch_size})"
    )

    def save_if_full():
        nonlocal shard_index, pending_shard
        if len(pending_shard) >= args.shard_size:
            save_shard(split_dir, shard_index, pending_shard, selected_layers)
            shard_index += 1
            pending_shard = []

    def add_feature(record, targets, features):
        record_id = str(record.get("id", "unknown"))
        if normalize_answer(features["answer_text"]) != normalize_answer(
            record["model_output"]
        ):
            raise RuntimeError(
                "Decoded output_token_ids do not match model_output: "
                f"{features['answer_text']!r} != {record['model_output']!r}"
            )
        if targets.numel() != features["word_states"].shape[0]:
            raise RuntimeError(
                f"Target/feature length mismatch: {targets.numel()} targets, "
                f"{features['word_states'].shape[0]} word states."
            )
        pending_shard.append({
            "id": record_id,
            "words": record["context_words"],
            "word_states": features["word_states"],
            "answer_mean": features["answer_mean"],
            "extras": features["extras"],
            "targets": targets,
            "extra_names": features["extra_names"],
        })
        save_if_full()

    progress = tqdm(total=len(records), desc=f"{split_name}-features")
    for start in range(0, len(records), args.feature_batch_size):
        batch_records = records[start:start + args.feature_batch_size]
        prepared = []

        # Prepare and validate each record independently, so one bad sample
        # never causes the other records in the same batch to be discarded.
        for record in batch_records:
            record_id = str(record.get("id", "unknown"))
            try:
                targets = record_targets(record)
                prep = wrapper._prepare_example(
                    text=record["model_input"],
                    context=record["context"],
                    context_words=record["context_words"],
                    saved_answer_ids=record["output_token_ids"],
                )
                prepared.append((record, targets, prep))
            except Exception as error:
                failed[record_id] = f"{type(error).__name__}: {error}"
                progress.set_postfix(failed=len(failed))
            finally:
                progress.update(1)

        if not prepared:
            continue

        # Similar-length sequences reduce padding and eager-attention memory.
        prepared.sort(key=lambda item: int(item[2]["full_ids"].shape[1]))

        try:
            batch_features = wrapper.extract_cache_features_batch(
                [item[2] for item in prepared],
                num_attention_layers=args.attention_layers,
                compute_gradients=not args.no_grad_features,
            )
            if len(batch_features) != len(prepared):
                raise RuntimeError(
                    f"Batch feature count mismatch: {len(batch_features)} "
                    f"features for {len(prepared)} examples."
                )
            for (record, targets, _), features in zip(prepared, batch_features):
                record_id = str(record.get("id", "unknown"))
                try:
                    add_feature(record, targets, features)
                    failed.pop(record_id, None)
                except Exception as error:
                    failed[record_id] = f"{type(error).__name__}: {error}"
                    progress.set_postfix(failed=len(failed))

        except Exception as batch_error:
            print(
                f"\n[{split_name}] batch of {len(prepared)} failed "
                f"({type(batch_error).__name__}: {batch_error}); retrying individually."
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Safe fallback: retry each valid sample through the original
            # single-example path. This also handles occasional OOM batches.
            for record, targets, _ in prepared:
                record_id = str(record.get("id", "unknown"))
                try:
                    features = wrapper.extract_cache_features(
                        text=record["model_input"],
                        context=record["context"],
                        context_words=record["context_words"],
                        saved_answer_ids=record["output_token_ids"],
                        num_attention_layers=args.attention_layers,
                        compute_gradients=not args.no_grad_features,
                    )
                    add_feature(record, targets, features)
                    failed.pop(record_id, None)
                except Exception as error:
                    failed[record_id] = f"{type(error).__name__}: {error}"
                    progress.set_postfix(failed=len(failed))
                finally:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    progress.close()

    if pending_shard:
        save_shard(split_dir, shard_index, pending_shard, selected_layers)

    failed_path = split_dir / "failed.json"
    with open(failed_path, "w", encoding="utf-8") as file:
        json.dump(failed, file, ensure_ascii=False, indent=2)

    cached_ids = load_completed_ids(split_dir)
    print(
        f"[{split_name}] completed: {len(cached_ids):,} | "
        f"failed: {len(failed):,} | "
        f"failed file: {failed_path}"
    )


# ---------------------------------------------------------------------------
# Argument resolution
# ---------------------------------------------------------------------------

def resolve_arguments(parser, args):
    """Fill every derived path / format from --model-name unless given explicitly."""
    if args.model_name is None and args.model:
        args.model_name = os.path.basename(os.path.normpath(args.model))

    needs_name = (
        args.model is None
        or args.cache_dir is None
        or (args.splits in ("both", "train") and args.train_jsonl is None)
        or (args.splits in ("both", "test") and args.test_jsonl is None)
    )
    if needs_name and not args.model_name:
        parser.error(
            "Give --model-name (e.g. gemma3-1b, qwen25-05b, qwen3-06b), "
            "or pass --model, --cache-dir and the needed --train-jsonl/--test-jsonl explicitly."
        )

    model_dir = os.path.join(args.base_dir, args.model_name or "")
    if args.model is None:
        args.model = os.path.join(args.models_dir, args.model_name)
    if args.cache_dir is None:
        args.cache_dir = os.path.join(model_dir, "feature_cache")
    if args.train_jsonl is None:
        args.train_jsonl = os.path.join(model_dir, "lime_scores", "train.jsonl")
    if args.test_jsonl is None:
        args.test_jsonl = os.path.join(model_dir, "lime_scores", "validation.jsonl")

    # Chat-message format.
    if args.model_type == "auto":
        label = f"{args.model_name or ''} {args.model}".lower()
        if "gemma" in label:
            args.prompt_format = "gemma"
        elif "qwen" in label:
            args.prompt_format = "qwen"
        else:
            parser.error("Could not infer the model type; pass --model-type gemma or qwen.")
    else:
        args.prompt_format = args.model_type

    # enable_thinking: must be identical to the value used in the LIME run.
    if args.enable_thinking == "auto":
        label = f"{args.model_name or ''} {args.model}".lower()
        args.enable_thinking_value = False if "qwen3" in label else None
    else:
        args.enable_thinking_value = {"default": None, "true": True, "false": False}[args.enable_thinking]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract WRACE features from existing LIME JSONL files (Gemma, Qwen, ...)."
    )
    parser.add_argument("--model-name", default=None,
                        help="Model folder name under --base-dir (gemma3-1b, qwen25-05b, qwen3-06b). "
                             "Derives JSONL, cache and model paths and the chat format.")
    parser.add_argument("--model-type", default="auto", choices=["auto", "gemma", "qwen"],
                        help="Chat-message format; auto infers it from the model name.")
    parser.add_argument("--enable-thinking", default="auto",
                        choices=["auto", "default", "true", "false"],
                        help="Forwarded to apply_chat_template. auto = False for Qwen3 only, "
                             "nothing otherwise. Must match the LIME run.")
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    parser.add_argument("--model", "--gemma-model", dest="model", default=None,
                        help="Explicit model path (default: <models-dir>/<model-name>).")
    parser.add_argument("--train-jsonl", default=None)
    parser.add_argument("--test-jsonl", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--splits", default="both", choices=["both", "train", "test"],
                        help="Which splits to extract (use test for validation-only datasets).")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
    )
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument(
        "--selected-layers", default=DEFAULT_SELECTED_LAYERS
    )
    parser.add_argument(
        "--attention-layers", type=int, default=DEFAULT_ATTENTION_LAYERS
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-grad-features", action="store_true")
    args = parser.parse_args()

    if args.shard_size < 1:
        parser.error("--shard-size must be >= 1.")
    if args.feature_batch_size < 1:
        parser.error("--feature-batch-size must be >= 1.")
    if args.attention_layers < 1:
        parser.error("--attention-layers must be >= 1.")
    if args.limit < 0:
        parser.error("--limit cannot be negative.")

    resolve_arguments(parser, args)

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"{device} is unavailable; visible CUDA devices: "
                f"{torch.cuda.device_count()}."
            )
        torch.cuda.set_device(device)

    train_path = Path(args.train_jsonl)
    test_path = Path(args.test_jsonl)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    selected_layers = parse_layers(args.selected_layers)

    print("=" * 78)
    print("WRACE feature extraction")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"Model name: {args.model_name} | path: {args.model}")
    print(f"Chat format: {args.prompt_format} | enable_thinking: {args.enable_thinking_value} "
          f"(must match the LIME run)")
    print(f"Splits: {args.splits}")
    if args.splits in ("both", "train"):
        print(f"Train JSONL: {train_path}")
    if args.splits in ("both", "test"):
        print(f"Test JSONL: {test_path}")
    print(f"Cache dir: {cache_dir}")
    print(f"Selected layers: {selected_layers}")
    print(f"Attention layers: {args.attention_layers}")
    print(f"Shard size: {args.shard_size}")
    print(f"Feature batch size: {args.feature_batch_size}")
    print(f"Gradient features: {not args.no_grad_features}")
    print("=" * 78)

    split_specs = []
    if args.splits in ("both", "train"):
        split_specs.append(("train", train_path))
    if args.splits in ("both", "test"):
        split_specs.append(("test", test_path))

    # Identify successful cached examples before spending time on preparation.
    completed = {}
    for split_name, _ in split_specs:
        split_dir = cache_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        completed[split_name] = load_completed_ids(split_dir)

    start_time = time.time()

    # Phase 1: reconstruct prompts and recover answer IDs from stored model_output.
    # This phase uses only the tokenizer; no second generation is performed.
    print("\n[phase 1/2] Reconstructing model_input and recovering stored answer token IDs...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
    )
    if not tokenizer.is_fast:
        raise RuntimeError("WRACE requires a fast tokenizer for offset mappings.")

    prepared_paths = {}
    preparation_failures = {}
    for split_name, source_path in split_specs:
        if not source_path.is_file():
            raise FileNotFoundError(f"JSONL file not found: {source_path}")

        prepared_path = cache_dir / f"{split_name}.prepared.jsonl"
        prepared_paths[split_name] = prepared_path

        count, failed = prepare_split_jsonl(
            split_name=split_name,
            source_path=source_path,
            prepared_path=prepared_path,
            completed_ids=completed[split_name],
            tokenizer=tokenizer,
            args=args,
        )
        preparation_failures[split_name] = failed
        print(
            f"[{split_name}] prepared: {count:,} | "
            f"tokenization failures: {len(failed):,}"
        )

    # Phase 2: load the model with eager attention and compute WRACE cache features.
    print("\n[phase 2/2] Loading the language model with eager attention...")
    dtype = get_dtype(args.dtype, device)
    feature_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).to(device).eval()

    wrapper = FeatureWrapper(
        gemma=feature_model,
        tokenizer=tokenizer,
        selected_layers=selected_layers,
        max_new_tokens=128,
        build_head=False,
    )
    wrapper.eval()

    for split_name, _ in split_specs:
        extract_split_features(
            split_name=split_name,
            prepared_path=prepared_paths[split_name],
            split_dir=cache_dir / split_name,
            wrapper=wrapper,
            args=args,
            selected_layers=selected_layers,
            initial_failed=preparation_failures[split_name],
        )

    elapsed = (time.time() - start_time) / 60.0
    print(f"\nFinished in {elapsed:.1f} minutes.")

    del wrapper, feature_model, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()