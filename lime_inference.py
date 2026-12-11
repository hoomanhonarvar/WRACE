"""
SQuAD-style QA + (Gemma | Qwen) + LIME(BLEURT) - Single GPU

The LIME methodology is kept unchanged:
    - Same per-example random seed: seed + dataset index.
    - Same word-removal perturbation algorithm.
    - Same prompts and generation settings.
    - Same BLEURT reference/candidate pairs.
    - Same cosine distance, kernel, and Weighted Ridge regression.

What is selectable at run time:
    --model_type {gemma,qwen}   chat-message format used for the prompt
                                gemma: content = [{"type": "text", "text": ...}]
                                qwen : content = "plain string"
    --model PATH                local path (or HF id) of the language model
    --dataset_path PATH         optional dataset saved with save_to_disk()
                                (e.g. produced by prepare_datasets.py); default is rajpurkar/squad
    --enable_thinking {default,true,false}
                                forwarded to apply_chat_template (Qwen3 only);
                                'default' passes nothing (same as the earlier runs)

Execution and resume behavior:
    - Runs in one process on one selected GPU; no Accelerate/distributed barriers.
    - The existing <out_dir>/<split>.jsonl is read to skip completed examples.
    - New records are appended directly to that same file.

Examples (physical GPU 5 is visible to PyTorch as cuda:0):
    CUDA_VISIBLE_DEVICES=5 python lime_inference.py --model_type gemma \
        --model /mnt/disk3/honarvar/models/gemma3-1b \
        --out_dir /mnt/disk3/honarvar/WRACE/gemma3-1b/lime_scores --split both --data_percent 10

    CUDA_VISIBLE_DEVICES=5 python lime_inference.py --model_type qwen \
        --model /mnt/disk3/honarvar/models/qwen3-06b \
        --out_dir /mnt/disk3/honarvar/WRACE/qwen3-06b/lime_scores --split both --data_percent 10

Sharing one dataset between two GPUs (run each line on its own GPU, then concatenate the files):
    CUDA_VISIBLE_DEVICES=2 python lime_inference.py ... --out_dir OUT/part0 --start 0   --end 500
    CUDA_VISIBLE_DEVICES=3 python lime_inference.py ... --out_dir OUT/part1 --start 500
"""

import argparse
import json
import os
import time

os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import torch

from datasets import load_dataset
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================================
# Configuration
# ============================================================================

DEFAULT_BLEURT = "lucadiliello/BLEURT-20-D12"

DEFAULT_NUM_SAMPLES = 1000
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_EXAMPLE_BATCH = 4
DEFAULT_GEN_BATCH = 256
DEFAULT_BLEURT_BATCH = 512
DEFAULT_KERNEL_WIDTH = 25


# ============================================================================
# Prompt
# ============================================================================

# The message format is selected once in main() with set_prompt_format().
PROMPT_FORMAT = "gemma"


def set_prompt_format(model_type):
    global PROMPT_FORMAT
    if model_type not in ("gemma", "qwen"):
        raise ValueError(f"Unknown model_type: {model_type}")
    PROMPT_FORMAT = model_type


def create_prompt(context, question):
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
    if PROMPT_FORMAT == "gemma":
        return [{
            "role": "user",
            "content": [{"type": "text", "text": text}]
        }]
    return [{"role": "user", "content": text}]


# ============================================================================
# BLEURT
# ============================================================================

def _patch_transformers_for_bleurt():
    """Compatibility patch for bleurt-pytorch with newer Transformers."""
    import transformers.pytorch_utils as pu

    def _unsupported(*args, **kwargs):
        raise NotImplementedError("Head pruning is not supported.")

    for name in ("find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(pu, name):
            setattr(pu, name, _unsupported)


class BleurtScorer:
    """Calculate BLEURT scores with length-sorted batches."""

    def __init__(self, name, device, batch_size=DEFAULT_BLEURT_BATCH):
        _patch_transformers_for_bleurt()
        from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer

        self.device = device
        self.batch_size = batch_size
        self.tok = BleurtTokenizer.from_pretrained(name)
        self.model = BleurtForSequenceClassification.from_pretrained(name).to(device).eval()

    @torch.inference_mode()
    def score(self, references, candidates):
        if len(references) != len(candidates):
            raise ValueError("References and candidates must have the same length.")
        if not references:
            return []

        # Approximate pair length using character counts, then tokenize each
        # micro-batch directly with __call__. This avoids a separate tokenizer.pad().
        order = sorted(
            range(len(references)),
            key=lambda idx: len(references[idx]) + len(candidates[idx])
        )
        scores = [0.0] * len(references)

        for start in range(0, len(order), self.batch_size):
            batch_indices = order[start:start + self.batch_size]
            batch_references = [references[idx] for idx in batch_indices]
            batch_candidates = [candidates[idx] for idx in batch_indices]

            enc = self.tok(
                batch_references,
                batch_candidates,
                padding=True,
                truncation=True,
                max_length=512,
                pad_to_multiple_of=8,
                return_tensors="pt"
            ).to(self.device)

            logits = self.model(**enc).logits.flatten().float().cpu().tolist()
            for idx, score in zip(batch_indices, logits):
                scores[idx] = score

        return scores


# ============================================================================
# Language model (Gemma / Qwen)
# ============================================================================

class LMRunner:
    """Generate answers with length-sorted, padded micro-batches."""

    def __init__(self, model_name, device, max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
                 gen_batch=DEFAULT_GEN_BATCH, enable_thinking=None):
        self.device = device
        self.gen_batch = gen_batch
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            attn_implementation="sdpa"
        ).to(device).eval()

        self.gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None
        }

    def render(self, messages):
        kwargs = {}
        if self.enable_thinking is not None:
            kwargs["enable_thinking"] = self.enable_thinking
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )

    @torch.inference_mode()
    def generate(self, list_of_messages):
        if not list_of_messages:
            return []

        texts = [self.render(messages) for messages in list_of_messages]

        # Sort by character length (a cheap proxy for token length), then use
        # the fast tokenizer's __call__ directly on each padded micro-batch.
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        answers = [None] * len(texts)

        for start in range(0, len(order), self.gen_batch):
            batch_indices = order[start:start + self.gen_batch]
            batch_texts = [texts[idx] for idx in batch_indices]

            enc = self.tok(
                batch_texts,
                return_tensors="pt",
                padding=True,
                pad_to_multiple_of=8,
                add_special_tokens=False,
                return_attention_mask=True
            ).to(self.device)

            input_width = enc["input_ids"].shape[1]
            out = self.model.generate(**enc, **self.gen_kwargs, use_cache=True)
            new_tokens = out[:, input_width:]
            decoded = self.tok.batch_decode(new_tokens, skip_special_tokens=True)

            for idx, answer in zip(batch_indices, decoded):
                answers[idx] = answer.strip()

        return answers


# ============================================================================
# LIME + BLEURT
# ============================================================================

class LimeBLEURTExplainer:
    """Prepare unchanged LIME perturbations and fit unchanged Weighted Ridge."""

    def __init__(self, kernel_width=DEFAULT_KERNEL_WIDTH):
        self.kernel_width = kernel_width

    def kernel(self, distances):
        distances = distances * 100
        return np.sqrt(np.exp(-(distances ** 2) / (self.kernel_width ** 2)))

    def perturb(self, words, num_samples, rng):
        """Generate the same word-removal perturbations and binary masks."""
        n_words = len(words)
        masks = np.ones((num_samples, n_words), dtype=int)

        for i in range(1, num_samples):
            n_remove = rng.integers(1, n_words)
            masks[i, rng.choice(n_words, n_remove, replace=False)] = 0

        texts = [
            " ".join(word for word, keep in zip(words, mask) if keep)
            for mask in masks
        ]
        return masks, texts

    def prepare(self, words, question, num_samples, rng):
        """Create one example's masks/prompts without running either model."""
        n_words = len(words)
        if n_words < 2:
            result = [{"index": 0, "word": words[0], "weight": 0.0}] if n_words else []
            return {
                "masks": None,
                "prompts": [],
                "perturb_time": 0.0,
                "lime": result,
                "intercept": 0.0,
                "regression_time": 0.0
            }

        t0 = time.perf_counter()
        masks, texts = self.perturb(words, num_samples, rng)
        prompts = [create_prompt(text, question) for text in texts]
        return {
            "masks": masks,
            "prompts": prompts,
            "perturb_time": time.perf_counter() - t0,
            "lime": None,
            "intercept": None,
            "regression_time": 0.0
        }

    def regress(self, words, masks, scores):
        """Run the original cosine-distance kernel and Weighted Ridge regression."""
        t0 = time.perf_counter()
        distances = pairwise_distances(
            masks,
            masks[0].reshape(1, -1),
            metric="cosine"
        ).ravel()
        weights = self.kernel(distances)

        reg = Ridge(alpha=1, random_state=0)
        reg.fit(masks, scores, sample_weight=weights)

        result = [
            {"index": i, "word": words[i], "weight": float(reg.coef_[i])}
            for i in range(len(words))
        ]
        return result, float(reg.intercept_), time.perf_counter() - t0


# ============================================================================
# Dataset processing
# ============================================================================

def load_split(args, split):
    """Load a split from a saved dataset directory, or from rajpurkar/squad."""
    if args.dataset_path:
        from datasets import load_from_disk
        dataset_dict = load_from_disk(args.dataset_path)
        if split not in dataset_dict:
            raise KeyError(
                f"Split '{split}' not found in {args.dataset_path}. "
                f"Available splits: {list(dataset_dict.keys())}"
            )
        return dataset_dict[split]
    return load_dataset("rajpurkar/squad", split=split)


def process_split(split, args, runner, bleurt, explainer, device):
    """Process the remaining examples on one GPU and append directly to JSONL."""
    ds = load_split(args, split)
    total_size = len(ds)

    # Select dataset percentage from the beginning.
    selected_size = min(total_size, int(total_size * args.data_percent / 100))
    if args.data_percent > 0 and total_size > 0:
        selected_size = max(1, selected_size)

    start = args.start
    end = min(args.end if args.end is not None else selected_size, selected_size)
    if args.max_examples is not None:
        end = min(end, start + args.max_examples)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{split}.jsonl")

    # Resume from the existing output. Read it completely before opening
    # the same file in append mode, so previously completed records are preserved.
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fin:
            for line in fin:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue

    indices = list(range(start, end))
    print(
        f"\n[{split}] Total: {total_size:,} | Selected: {selected_size:,} "
        f"({args.data_percent}%) | Processing: [{start}, {end})"
    )
    print(
        f"[{split}] Single process on {device}: {len(indices):,} assigned | "
        f"{len(done):,} already completed"
    )

    processed = 0
    progress = tqdm(total=len(indices), desc=f"{split}-single-gpu")

    with open(out_path, "a", encoding="utf-8") as fout:
        for batch_start in range(0, len(indices), args.example_batch):
            batch_indices = indices[batch_start:batch_start + args.example_batch]
            batch_items = []

            for idx in batch_indices:
                example = ds[idx]
                if example["id"] not in done:
                    batch_items.append((idx, example))

            if not batch_items:
                progress.update(len(batch_indices))
                continue

            # Prepare all original prompts, then generate their answers together.
            original_prompts = [
                create_prompt(" ".join(example["context"].split()), example["question"])
                for _, example in batch_items
            ]
            t0 = time.perf_counter()
            original_answers = runner.generate(original_prompts)
            original_batch_time = time.perf_counter() - t0

            states = []
            flat_perturbed_prompts = []
            flat_references = []

            # Preserve the original independent RNG seed for every example.
            for (idx, example), original_answer in zip(batch_items, original_answers):
                words = example["context"].split()
                question = example["question"]
                rng = np.random.default_rng(args.seed + idx)
                prepared = explainer.prepare(words, question, args.num_samples, rng)

                state = {
                    "idx": idx,
                    "example": example,
                    "words": words,
                    "question": question,
                    "original_answer": original_answer,
                    **prepared
                }
                state["prompt_count"] = len(state["prompts"])
                state["score_start"] = len(flat_references)

                flat_perturbed_prompts.extend(state["prompts"])
                flat_references.extend([original_answer] * state["prompt_count"])
                states.append(state)

            # Run all perturbation generations as pooled, length-sorted batches.
            t0 = time.perf_counter()
            flat_answers = runner.generate(flat_perturbed_prompts) if flat_perturbed_prompts else []
            perturbed_batch_time = time.perf_counter() - t0

            # Score all pairs together; score() restores the original pair order.
            t0 = time.perf_counter()
            flat_scores = bleurt.score(flat_references, flat_answers) if flat_references else []
            bleurt_batch_time = time.perf_counter() - t0

            total_perturbations = len(flat_perturbed_prompts)
            cursor = 0
            for state in states:
                count = state["prompt_count"]
                state["scores"] = flat_scores[cursor:cursor + count]
                cursor += count

                if state["masks"] is not None:
                    state["lime"], state["intercept"], state["regression_time"] = explainer.regress(
                        state["words"], state["masks"], state["scores"]
                    )

            # Shared model-stage times are apportioned by each example's
            # number of perturbations. This keeps per-record timings useful
            # while the actual model execution is shared across this batch.
            original_time_per_example = original_batch_time / len(states)
            records = []

            for state in states:
                count = state["prompt_count"]
                if total_perturbations:
                    llm_time = perturbed_batch_time * count / total_perturbations
                    bleurt_time = bleurt_batch_time * count / total_perturbations
                else:
                    llm_time = bleurt_time = 0.0

                lime_total = (
                    state["perturb_time"] + llm_time + bleurt_time + state["regression_time"]
                )
                example = state["example"]
                record = {
                    "id": example["id"],
                    "split": split,
                    "title": example["title"],
                    "question": state["question"],
                    "context": example["context"],
                    "context_words": state["words"],
                    "model_output": state["original_answer"],
                    "gold_answers": example["answers"]["text"],
                    "gold_answer_starts": [
                        int(x) for x in example["answers"]["answer_start"]
                    ],
                    "lime_importance": state["lime"],
                    "lime_intercept": state["intercept"],
                    "lime_num_samples": args.num_samples,
                    "lime_time_sec": round(lime_total, 4),
                    # Key name kept for compatibility with existing records;
                    # it holds the time of the original (unperturbed) generation.
                    "original_gemma_time_sec": round(original_time_per_example, 4),
                    "lime_time_breakdown_sec": {
                        "perturb": round(state["perturb_time"], 4),
                        "llm": round(llm_time, 4),
                        "bleurt": round(bleurt_time, 4),
                        "regression": round(state["regression_time"], 4)
                    }
                }
                # Optional field, present only for adversarial datasets from prepare_datasets.py.
                if "distractor" in example:
                    record["distractor"] = example["distractor"]
                records.append(record)

            # Append completed records immediately, preserving resumability.
            for record in records:
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                done.add(record["id"])
            fout.flush()

            processed += len(records)
            progress.update(len(batch_indices))

    progress.close()
    print(
        f"[{split}] Finished. Newly processed: {processed:,} | "
        f"Previously completed: {len(done) - processed:,}"
    )
    print(f"[{split}] Output: {out_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="SQuAD-style QA + (Gemma | Qwen) + LIME(BLEURT) - Single GPU"
    )
    parser.add_argument("--model_type", required=True, choices=["gemma", "qwen"],
                        help="Chat message format: gemma (list of text parts) or qwen (plain string).")
    parser.add_argument("--model", required=True,
                        help="Path (or HF id) of the language model.")
    parser.add_argument("--out_dir", required=True,
                        help="Directory for <split>.jsonl outputs.")
    parser.add_argument("--split", default="both", choices=["train", "validation", "both"])
    parser.add_argument("--dataset_path", default=None,
                        help="Dataset saved with save_to_disk(); default is rajpurkar/squad.")
    parser.add_argument("--enable_thinking", default="default", choices=["default", "true", "false"],
                        help="Forwarded to apply_chat_template (Qwen3). 'default' passes nothing.")
    parser.add_argument("--bleurt", default=DEFAULT_BLEURT)
    parser.add_argument("--data_percent", type=float, default=10.0)
    parser.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--example_batch", type=int, default=DEFAULT_EXAMPLE_BATCH)
    parser.add_argument("--gen_batch", type=int, default=DEFAULT_GEN_BATCH)
    parser.add_argument("--bleurt_batch", type=int, default=DEFAULT_BLEURT_BATCH)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not 0 < args.data_percent <= 100:
        parser.error("--data_percent must be greater than 0 and at most 100.")
    if args.num_samples < 1:
        parser.error("--num_samples must be at least 1.")
    if args.max_new_tokens < 1:
        parser.error("--max_new_tokens must be at least 1.")
    if min(args.example_batch, args.gen_batch, args.bleurt_batch) < 1:
        parser.error("All batch sizes must be at least 1.")
    if args.start < 0:
        parser.error("--start cannot be negative.")
    if args.end is not None and args.end < args.start:
        parser.error("--end must be greater than or equal to --start.")
    if args.max_examples is not None and args.max_examples < 1:
        parser.error("--max_examples must be at least 1.")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Set CUDA_VISIBLE_DEVICES to the GPU you want to use."
        )

    set_prompt_format(args.model_type)
    enable_thinking = {"default": None, "true": True, "false": False}[args.enable_thinking]

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    os.makedirs(args.out_dir, exist_ok=True)

    print("\n" + "=" * 72)
    print("Single-GPU LIME Inference")
    print("Distributed execution: disabled")
    print(f"Device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"Model type: {args.model_type} | Model: {args.model} | enable_thinking: {args.enable_thinking}")
    print(f"Dataset: {args.dataset_path or 'rajpurkar/squad'}")
    print(
        f"Example batch: {args.example_batch} | LM batch: {args.gen_batch} | "
        f"BLEURT batch: {args.bleurt_batch}"
    )
    print(f"Output directory: {args.out_dir}")
    print("=" * 72)

    runner = LMRunner(args.model, device, args.max_new_tokens, args.gen_batch,
                      enable_thinking=enable_thinking)
    bleurt = BleurtScorer(args.bleurt, device, batch_size=args.bleurt_batch)
    explainer = LimeBLEURTExplainer(kernel_width=DEFAULT_KERNEL_WIDTH)

    splits = ["train", "validation"] if args.split == "both" else [args.split]
    start_time = time.time()

    for split in splits:
        process_split(split, args, runner, bleurt, explainer, device)

    print(f"\nFinished in {(time.time() - start_time) / 60:.1f} minutes.")

    del runner, bleurt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()