import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", default="/mnt/disk3/honarvar/WRACE/experiments")
    parser.add_argument("--dataset", default="/mnt/disk3/honarvar/datasets/squad")
    parser.add_argument("--splits", nargs="+", default=["train", "validation"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    parser.add_argument("--device-map", default="cuda:6")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_model_and_tokenizer(args):
    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise ValueError(
            "A fast tokenizer is required for word-level embedding alignment."
        )

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            raise ValueError(
                "Tokenizer has no pad token or EOS token. Configure one explicitly."
            )

    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.dtype],
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    model.eval()

    return model, tokenizer


def get_input_device(model):
    embedding_device = model.get_input_embeddings().weight.device
    if embedding_device.type != "meta":
        return embedding_device

    device_map = getattr(model, "hf_device_map", {})
    for device in device_map.values():
        if device not in ("meta", "disk"):
            return torch.device(device)

    raise RuntimeError("Could not determine the model input device.")


def build_prompt(context, question):
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def load_split(dataset_name, split, limit=None):
    dataset = load_dataset(dataset_name, split=split)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    return dataset


def load_existing_records(samples_path):
    records = {}
    if not samples_path.exists():
        return records

    with samples_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                records[str(record["id"])] = record
            except (json.JSONDecodeError, KeyError):
                continue

    return records


def tokenize_batch(tokenizer, prompts, max_input_tokens):
    encoded = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
        return_tensors="pt",
        return_offsets_mapping=True,
    )

    offsets = encoded.pop("offset_mapping").tolist()
    model_inputs = {
        key: value
        for key, value in encoded.items()
        if key in ("input_ids", "attention_mask")
    }
    return model_inputs, offsets


def generate_answers(model, tokenizer, model_inputs, args):
    device = get_input_device(model)
    model_inputs = {key: value.to(device) for key, value in model_inputs.items()}

    generation_args = {
        "max_new_tokens": args.max_new_tokens,
        "num_beams": args.num_beams,
        "do_sample": args.do_sample,
        "repetition_penalty": args.repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    if args.do_sample:
        generation_args["temperature"] = max(args.temperature, 1e-5)
        generation_args["top_p"] = args.top_p

    with torch.inference_mode():
        generated = model.generate(**model_inputs, **generation_args)

    prompt_width = model_inputs["input_ids"].shape[1]
    continuation_ids = generated[:, prompt_width:]

    answers = tokenizer.batch_decode(
        continuation_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    return [
        answer.strip()
        for answer in answers
    ], continuation_ids.detach().cpu()


def get_context_words(context):
    return [
        (match.group(), match.start(), match.end())
        for match in re.finditer(r"\S+", context)
    ]


def get_word_token_indices(offsets, context_start, word_start, word_end):
    absolute_start = context_start + word_start
    absolute_end = context_start + word_end

    indices = []
    for index, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        if start < absolute_end and end > absolute_start:
            indices.append(index)

    return indices


def extract_word_embeddings(hidden_states, offsets, context):
    """
    Returns:
        words: list[str]
        avg_all_layers: float32 array [num_words, hidden_size]
        each_layer: float32 array [num_words, num_layers, hidden_size]
    """
    # hidden_states[0] is the input embedding output.
    transformer_states = hidden_states[1:]
    if not transformer_states:
        raise RuntimeError("The model returned no Transformer hidden states.")

    context_start = len("Context:\n")
    words_with_positions = get_context_words(context)

    layer_arrays = [
        state[0].detach().float().cpu().numpy()
        for state in transformer_states
    ]

    words = []
    word_vectors = []

    for word, start, end in words_with_positions:
        token_indices = get_word_token_indices(
            offsets, context_start, start, end
        )
        if not token_indices:
            continue

        per_layer = []
        for layer in layer_arrays:
            token_vectors = layer[token_indices]
            per_layer.append(token_vectors.mean(axis=0))

        # [num_layers, hidden_size]
        per_layer = np.stack(per_layer, axis=0)
        word_vectors.append(per_layer)
        words.append(word)

    hidden_size = layer_arrays[-1].shape[-1]
    num_layers = len(layer_arrays)

    if not word_vectors:
        return (
            words,
            np.empty((0, hidden_size), dtype=np.float32),
            np.empty((0, num_layers, hidden_size), dtype=np.float32),
        )

    # [num_words, num_layers, hidden_size]
    each_layer = np.stack(word_vectors, axis=0)

    # Average each word vector over Transformer layers.
    # [num_words, hidden_size]
    avg_all_layers = each_layer.mean(axis=1)

    return words, avg_all_layers, each_layer


def extract_answer_embedding(model, prompt_ids, answer_ids):
    """
    Mean final-layer hidden state of generated answer tokens.
    Returns a float32 vector [hidden_size].
    """
    hidden_size = model.config.hidden_size

    if answer_ids.numel() == 0:
        return np.zeros(hidden_size, dtype=np.float32)

    input_device = get_input_device(model)
    full_ids = torch.cat(
        [prompt_ids, answer_ids.to(prompt_ids.device)],
        dim=0,
    ).unsqueeze(0).to(input_device)

    attention_mask = torch.ones_like(full_ids)

    with torch.inference_mode():
        outputs = model(
            input_ids=full_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

    # Final layer: [1, sequence_length, hidden_size]
    final_states = outputs.hidden_states[-1]
    answer_start = prompt_ids.numel()
    answer_states = final_states[:, answer_start:, :]

    embedding = answer_states[0].float().mean(dim=0)
    return embedding.detach().cpu().numpy().astype(np.float32)


def get_reference_answers(example):
    answers = example.get("answers", {})
    return answers.get("text", []) or []


def normalize_answer(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match_score(prediction, reference):
    return float(
        normalize_answer(prediction) == normalize_answer(reference)
    )


def token_f1_score(prediction, reference):
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()

    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)

    common = {}
    for token in pred_tokens:
        common[token] = common.get(token, 0) + 1

    overlap = 0
    for token in ref_tokens:
        if common.get(token, 0) > 0:
            overlap += 1
            common[token] -= 1

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def calculate_metrics(prediction, references):
    if not references:
        references = [""]

    em = max(exact_match_score(prediction, ref) for ref in references)
    f1 = max(token_f1_score(prediction, ref) for ref in references)
    return em, f1


def save_embedding_file(
    path,
    words,
    avg_all_layers,
    each_layer,
    answer_embedding,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        words=np.asarray(words, dtype=str),
        word_embeddings_avg_all_layers=avg_all_layers,
        word_embeddings_each_layer=each_layer,
        generated_answer_embedding=answer_embedding,
    )


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def process_batch(
    batch,
    model,
    tokenizer,
    args,
    split,
    embedding_dir,
    samples_path,
):
    prompts = [
        build_prompt(example["context"], example["question"])
        for example in batch
    ]

    model_inputs, offsets_batch = tokenize_batch(
        tokenizer, prompts, args.max_input_tokens
    )

    answers, generated_ids = generate_answers(
        model, tokenizer, model_inputs, args
    )

    device = get_input_device(model)
    model_inputs_device = {
        key: value.to(device)
        for key, value in model_inputs.items()
    }

    # A separate forward pass is needed to obtain hidden states for all
    # input tokens. It is performed once per batch, not once per example.
    with torch.inference_mode():
        input_outputs = model(
            **model_inputs_device,
            output_hidden_states=True,
            use_cache=False,
        )

    saved = []

    for index, example in enumerate(batch):
        example_id = str(example["id"])
        context = example["context"]
        question = example["question"]
        references = get_reference_answers(example)
        generated_answer = answers[index]

        # Recover the unpadded prompt token IDs.
        attention_mask = model_inputs["attention_mask"][index].cpu().bool()
        prompt_ids = model_inputs["input_ids"][index].cpu()[attention_mask]

        # Keep generated token IDs but remove padding and special tokens.
        raw_answer_ids = generated_ids[index]
        special_ids = set(tokenizer.all_special_ids)
        answer_ids = [
            int(token_id)
            for token_id in raw_answer_ids.tolist()
            if int(token_id) not in special_ids
        ]
        answer_ids = torch.tensor(answer_ids, dtype=torch.long)

        # Select this sample's hidden states, removing left-padding positions.
        sample_hidden_states = []
        valid_positions = torch.where(attention_mask)[0].tolist()

        for layer_state in input_outputs.hidden_states:
            selected = layer_state[index, valid_positions, :]
            sample_hidden_states.append(selected.unsqueeze(0))

        sample_offsets = [
            offsets_batch[index][position]
            for position in valid_positions
        ]

        words, avg_all_layers, each_layer = extract_word_embeddings(
            sample_hidden_states,
            sample_offsets,
            context,
        )

        answer_embedding = extract_answer_embedding(
            model,
            prompt_ids,
            answer_ids,
        )

        em, f1 = calculate_metrics(generated_answer, references)

        embedding_path = embedding_dir / f"{example_id}.npz"
        save_embedding_file(
            embedding_path,
            words,
            avg_all_layers,
            each_layer,
            answer_embedding,
        )

        record = {
            "id": example_id,
            "text": context,
            "question": question,
            "generated_answer": generated_answer,
            "true_label": example.get("answers", {}),
            "model_name": args.model_name,
            "model_path": args.model_path,
            "split": split,
            "exact_match": em,
            "token_f1": f1,
            "embedding_file": str(embedding_path),
            "num_context_words_embedded": len(words),
        }

        append_jsonl(samples_path, record)
        saved.append(record)

    return saved


def summarize_records(records):
    if not records:
        return {
            "total_examples": 0,
            "average_exact_match": 0.0,
            "average_token_f1": 0.0,
        }

    return {
        "total_examples": len(records),
        "average_exact_match": float(
            np.mean([row["exact_match"] for row in records])
        ),
        "average_token_f1": float(
            np.mean([row["token_f1"] for row in records])
        ),
    }


def run_split(split, model, tokenizer, args, model_dir):
    split_dir = model_dir / split
    embedding_dir = split_dir / "embeddings"
    samples_path = split_dir / "samples.jsonl"
    metrics_path = split_dir / "metrics.json"

    split_dir.mkdir(parents=True, exist_ok=True)
    embedding_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_split(args.dataset, split, args.limit)
    existing = {} if args.no_resume else load_existing_records(samples_path)

    pending = [
        example for example in dataset
        if str(example["id"]) not in existing
    ]

    start_time = time.time()
    new_records = []

    for start in tqdm(
        range(0, len(pending), args.batch_size),
        desc=f"{split}",
    ):
        batch = pending[start:start + args.batch_size]

        records = process_batch(
            batch=batch,
            model=model,
            tokenizer=tokenizer,
            args=args,
            split=split,
            embedding_dir=embedding_dir,
            samples_path=samples_path,
        )
        new_records.extend(records)

        if args.save_every > 0 and len(new_records) % args.save_every == 0:
            existing.update({row["id"]: row for row in new_records})
            write_json(metrics_path, {
                **summarize_records(list(existing.values())),
                "new_examples_this_run": len(new_records),
                "elapsed_seconds_this_run": round(
                    time.time() - start_time, 2
                ),
            })

    all_records = load_existing_records(samples_path)
    all_records.update({row["id"]: row for row in new_records})

    metrics = {
        **summarize_records(list(all_records.values())),
        "new_examples_this_run": len(new_records),
        "elapsed_seconds_this_run": round(time.time() - start_time, 2),
        "batch_size": args.batch_size,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "num_beams": args.num_beams,
        "do_sample": args.do_sample,
    }
    write_json(metrics_path, metrics)

    print(f"[{split}] saved: {samples_path}")
    print(f"[{split}] embeddings: {embedding_dir}")
    print(f"[{split}] metrics: {metrics_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model_dir = Path(args.output_dir) / args.model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(args)

    write_json(model_dir / "metadata.json", vars(args))

    for split in args.splits:
        run_split(split, model, tokenizer, args, model_dir)


if __name__ == "__main__":
    main()