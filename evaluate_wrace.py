#!/usr/bin/env python
"""
Essential Evaluation Suite for WRACE, LIME, Prompt and Random
=============================================================

هدف:
ارزیابی checkpoint نهایی WRACE روی SQuAD Validation (به‌عنوان Test) و مقایسه با LIME،
Prompt و Random. این اسکریپت هیچ مرحله آموزشی ندارد.

مستقل از مدل: همین اسکریپت برای Gemma و Qwen (2.5 / 3) کار می‌کند. معمولاً فقط یک آرگومان لازم است:
    --model_name  نام پوشه‌ی مدل زیر --base_dir (مثلاً gemma3-1b ، qwen25-05b ، qwen3-06b)
از روی آن مسیرها و فرمت پیام ساخته می‌شود:
    test jsonl  : <base_dir>/<model_name>/lime_scores/validation.jsonl
    cache dir   : <base_dir>/<model_name>/feature_cache
    checkpoint  : <base_dir>/<model_name>/lime_regressor_v2/best_model.pt
    output dir  : <base_dir>/<model_name>/essential_evaluation
    model path  : <models_dir>/<model_name>
    chat format : از روی نام مدل (gemma | qwen)؛ با --model_type قابل تغییر
هر کدام را می‌توان صریحاً override کرد (مثلاً برای دیتاست دیگر).

آزمایش‌ها:
1. Regression fidelity: MSE، RMSE، MAE، Pearson، Spearman، Kendall و R².
2. Ranking fidelity: Precision@K، Recall@K، F1@K و NDCG@K با LIME به‌عنوان مرجع.
3. Keep Top-K / Remove Top-K برای هر چهار روش.
4. BLEURT، SQuAD EM و Token F1 برای پاسخ‌های تغییر‌یافته.
5. Sufficiency و Comprehensiveness بر اساس BLEURT.
6. Paired cluster bootstrap با واحد بازنمونه‌گیری context paragraph.
7. Efficiency: زمان LIME ذخیره‌شده، WRACE head-only، Prompt، Random، candidate generation،
   BLEURT، throughput و GPU memory.

تعریف امتیاز:
BLEURT(original_model_answer, perturbed_model_answer)

Keep Top-K:
فقط K کلمه برتر در context باقی می‌مانند.

Remove Top-K:
K کلمه برتر از context حذف می‌شوند.

Sufficiency(K) = BLEURT(full, full) - BLEURT(full, keep_top_k)
Comprehensiveness(K) = BLEURT(full, full) - BLEURT(full, remove_top_k)

نکته:
WRACE فقط روی featureهای مدل از قبل استخراج‌شده اجرا می‌شود؛ زمان استخراج feature در
زمان WRACE لحاظ نشده است. LIME از lime_time_sec در JSONL خوانده می‌شود. این نسبت، speedup
end-to-end نیست.

Ranking:
در این نسخه ranking بر اساس وزن علامت‌دار و نزولی است؛ یعنی وزن مثبت بزرگ‌تر اولویت دارد.
این تعریف با مقایسه مستقیم ضرایب LIME سازگار است و عمداً از قدرمطلق استفاده نمی‌کند.

پرومپت candidate:
--candidate_prompt lime  (پیش‌فرض) عیناً همان create_prompt اجرای LIME است، پس پاسخ مرجع و
                          پاسخ‌های perturbed با یک قالب ساخته می‌شوند.
--candidate_prompt legacy پرومپت یک‌خطی نسخه‌های قدیمی (فقط برای بازتولید نتایج قبلی).

enable_thinking:
باید با اجرای LIME یکی باشد. پیش‌فرض auto: برای مدل‌های qwen3 مقدار False و برای بقیه هیچ چیز پاس
داده نمی‌شود.

نمونه اجرا:
CUDA_VISIBLE_DEVICES=5 python evaluate_wrace_essential.py --model_name gemma3-1b
CUDA_VISIBLE_DEVICES=5 python evaluate_wrace_essential.py --model_name qwen3-06b --max_examples 20
"""

import argparse
import csv
import hashlib
import json
import os
import re
import string
import time
from collections import defaultdict
from contextlib import nullcontext
from glob import glob

import numpy as np
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from wrace import SimpleLimeHead


DEFAULT_BASE_DIR = "/mnt/disk3/honarvar/WRACE"
DEFAULT_MODELS_DIR = "/mnt/disk3/honarvar/models"


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def sync_cuda(device):
    """همگام‌سازی CUDA برای اندازه‌گیری دقیق زمان عملیات GPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def json_safe(value):
    """تبدیل مقادیر NumPy و مقادیر غیرمتناهی به انواع قابل ذخیره در JSON."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().tolist())
    return value


def context_cluster_id(context):
    """ساخت شناسه ثابت برای گروه‌بندی سؤال‌هایی که context یکسان دارند."""
    normalized = " ".join(context.split())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def autocast_context(device):
    """فعال‌سازی BF16 برای inference روی GPUهای سازگار."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def format_number(value, digits=4):
    """نمایش امن مقادیر عددی و None/NaN."""
    if value is None:
        return "N/A"
    try:
        value = float(value)
        return f"{value:.{digits}f}" if np.isfinite(value) else "N/A"
    except (TypeError, ValueError):
        return "N/A"


def gpu_memory_gb(device):
    """گزارش حافظه فعلی GPU."""
    if device.type != "cuda":
        return None, None
    return (torch.cuda.memory_allocated(device) / 1024**3,
            torch.cuda.memory_reserved(device) / 1024**3)


def print_stage(message):
    """چاپ عنوان مرحله با قالب یکسان."""
    print(f"\n{'=' * 100}\n{message}\n{'=' * 100}", flush=True)


# -----------------------------------------------------------------------------
# Prompt / message construction
# -----------------------------------------------------------------------------

def user_message(text, prompt_format="gemma"):
    """ساخت پیام user مطابق فرمت chat template مدل.

    gemma: content به‌صورت لیست بخش‌های متنی
    qwen : content به‌صورت رشته ساده
    """
    if prompt_format == "gemma":
        return [{"role": "user", "content": [{"type": "text", "text": text}]}]
    if prompt_format == "qwen":
        return [{"role": "user", "content": text}]
    raise ValueError(f"Unknown prompt_format: {prompt_format}")


def lime_prompt_text(context, question):
    """متن پرومپت دقیقاً مطابق create_prompt در اجرای LIME (شامل newlineهای ابتدا و انتها)."""
    return f"""
Read the context carefully.

Answer the question in one short sentence.
Use only information from the context.

Context:
{context}

Question:
{question}

Answer:
"""


def legacy_prompt_text(context, question):
    """پرومپت یک‌خطی نسخه‌های قدیمی این اسکریپت (فقط برای بازتولید نتایج قبلی)."""
    return (
        "Read the context carefully. Answer the question in one short sentence. "
        "Use only information from the context.\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
    )


def candidate_message(context, question, prompt_format, candidate_prompt):
    """ساخت پیام candidate برای یک context دست‌کاری‌شده."""
    if candidate_prompt == "lime":
        text = lime_prompt_text(context, question)
    else:
        text = legacy_prompt_text(context, question)
    return user_message(text, prompt_format)


# -----------------------------------------------------------------------------
# SQuAD answer metrics
# -----------------------------------------------------------------------------

def normalize_squad_answer(text):
    """نرمال‌سازی پاسخ مطابق معیار SQuAD."""
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def squad_exact_match(prediction, gold_answers):
    """محاسبه Exact Match و انتخاب بهترین تطبیق بین تمام جواب‌های Gold."""
    prediction = normalize_squad_answer(prediction)
    return float(any(prediction == normalize_squad_answer(answer) for answer in gold_answers))


def squad_token_f1(prediction, gold_answers):
    """محاسبه بیشترین Token-level F1 بین پاسخ پیش‌بینی‌شده و جواب‌های Gold."""
    prediction_tokens = normalize_squad_answer(prediction).split()
    best_f1 = 0.0
    for answer in gold_answers:
        gold_tokens = normalize_squad_answer(answer).split()
        if not prediction_tokens or not gold_tokens:
            score = float(prediction_tokens == gold_tokens)
        else:
            pred_counts, gold_counts = defaultdict(int), defaultdict(int)
            for token in prediction_tokens:
                pred_counts[token] += 1
            for token in gold_tokens:
                gold_counts[token] += 1
            overlap = sum(min(count, gold_counts[token]) for token, count in pred_counts.items())
            if overlap == 0:
                score = 0.0
            else:
                precision = overlap / len(prediction_tokens)
                recall = overlap / len(gold_tokens)
                score = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, score)
    return best_f1


def answer_quality(prediction, gold_answers):
    """محاسبه EM و F1 پاسخ نسبت به تمام جواب‌های Gold موجود در SQuAD."""
    gold_answers = gold_answers or [""]
    return squad_exact_match(prediction, gold_answers), squad_token_f1(prediction, gold_answers)


# -----------------------------------------------------------------------------
# Dataset and feature-cache join
# -----------------------------------------------------------------------------

class SQuADEvaluationDataset:
    """اتصال رکوردهای JSONL به shardهای feature cache بر اساس id."""

    def __init__(self, jsonl_path, cache_dir, cache_split="test", allow_missing_cache=False):
        self.jsonl_path = jsonl_path
        self.records = []
        with open(jsonl_path, "r", encoding="utf-8") as source:
            for line_number, line in enumerate(tqdm(source, desc="Reading validation JSONL", unit="line")):
                if line.strip():
                    record = json.loads(line)
                    if "id" not in record:
                        raise KeyError(f"Missing id at JSONL line {line_number + 1}")
                    record["id"] = str(record["id"])
                    self.records.append(record)

        shard_paths = sorted(glob(os.path.join(cache_dir, cache_split, "shard_*.pt")))
        if not shard_paths:
            raise FileNotFoundError(f"No cache shards found in {os.path.join(cache_dir, cache_split)}")

        self.cache_index = {}
        self.cache_metadata = []
        for shard_path in tqdm(shard_paths, desc="Indexing feature-cache shards", unit="shard"):
            shard = torch.load(shard_path, map_location="cpu", weights_only=True)
            if shard.get("empty"):
                continue
            metadata = {
                "path": shard_path,
                "selected_layers": list(shard.get("selected_layers", [])),
                "extra_names": list(shard.get("extra_names", [])),
            }
            self.cache_metadata.append(metadata)
            lengths = shard["lengths"].tolist()
            offset = 0
            for i, record_id in enumerate(shard["ids"]):
                record_id = str(record_id)
                length = int(lengths[i])
                if record_id in self.cache_index:
                    raise RuntimeError(f"Duplicate id in feature cache: {record_id}")
                self.cache_index[record_id] = {
                    "path": shard_path, "index": i, "start": offset,
                    "end": offset + length, "words": shard["words"][i],
                }
                offset += length
            del shard

        self.items, missing = [], []
        for record in tqdm(self.records, desc="Matching JSONL with cache", unit="record"):
            entry = self.cache_index.get(record["id"])
            if entry is None:
                missing.append(record["id"])
                continue
            words = record.get("context_words")
            if not isinstance(words, list):
                raise KeyError(f"context_words missing or invalid for id={record['id']}")
            if words != entry["words"]:
                raise RuntimeError(
                    f"Word alignment mismatch for id={record['id']}: JSONL={len(words)} words, "
                    f"cache={len(entry['words'])} words. JSONL/cache versions must match."
                )
            self.items.append((record, entry))

        print(f"[cache join] JSONL={len(self.records):,} | matched={len(self.items):,} | "
              f"missing={len(missing):,} | shards={len(shard_paths):,}", flush=True)
        if missing:
            print(f"[cache join] First missing IDs: {missing[:10]}", flush=True)
            if not allow_missing_cache:
                raise RuntimeError(
                    f"{len(missing)} JSONL records have no matching cache entry. "
                    "Fix the cache/JSONL mismatch or explicitly pass --allow_missing_cache."
                )
        if not self.items:
            raise RuntimeError("No JSONL records matched the feature-cache ids.")

        self._loaded_path = None
        self._loaded_shard = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        record, entry = self.items[index]
        if self._loaded_path != entry["path"]:
            self._loaded_shard = torch.load(entry["path"], map_location="cpu", weights_only=True)
            self._loaded_path = entry["path"]

        shard = self._loaded_shard
        start, end = entry["start"], entry["end"]
        words = record["context_words"]
        lime_scores = np.zeros(len(words), dtype=np.float32)
        for item in record.get("lime_importance", []):
            word_index = int(item["index"])
            if 0 <= word_index < len(lime_scores):
                lime_scores[word_index] = float(item["weight"])

        cached_targets = shard["targets"][start:end].float()
        if cached_targets.numel() != len(words):
            raise RuntimeError(f"Target/word length mismatch for id={record['id']}")
        if not np.allclose(cached_targets.numpy(), lime_scores, rtol=1e-5, atol=1e-7):
            raise RuntimeError(
                f"Cached LIME targets do not match validation JSONL for id={record['id']}. "
                "Checkpoint, feature cache and JSONL must be from the same data version."
            )

        target_rms = float(cached_targets.square().mean().sqrt())
        if not np.isfinite(target_rms):
            raise RuntimeError(f"Non-finite target RMS for id={record['id']}")
        # اگر RMS صفر باشد، تمام targetها صفرند و rescaling خروجی نیز باید صفر بماند.
        return {
            "index": index, "record": record, "words": words,
            "word_states": shard["word_states"][start:end],
            "answer_mean": shard["answer_mean"][entry["index"]],
            "extras": shard["extras"][start:end],
            "target_rms": target_rms, "lime_scores": lime_scores,
            "cluster_id": context_cluster_id(record["context"]),
        }


def iter_batches(dataset, start, max_examples, batch_size):
    """تولید batchهای کوچک بدون بارگذاری کل embeddingها در حافظه."""
    stop = len(dataset) if max_examples is None else min(len(dataset), start + max_examples)
    batch = []
    for index in range(start, stop):
        batch.append(dataset[index])
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


# -----------------------------------------------------------------------------
# Language-model generation (Gemma / Qwen / any chat causal LM)
# -----------------------------------------------------------------------------

class LMGenerator:
    """بارگذاری مدل زبانی و اجرای greedy generation با batch و مرتب‌سازی طول ورودی.

    enable_thinking=None یعنی هیچ آرگومانی به chat template داده نمی‌شود.
    """

    def __init__(self, model_name, device, enable_thinking=None):
        self.device = device
        self.enable_thinking = enable_thinking
        print_stage("Loading language model tokenizer and model")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=self.dtype).to(device).eval()
        print(f"[LM] model={model_name} | dtype={self.dtype} | device={device} | "
              f"enable_thinking={enable_thinking}", flush=True)

    def render(self, messages):
        """رندر پیام با chat template مدل."""
        kwargs = {}
        if self.enable_thinking is not None:
            kwargs["enable_thinking"] = self.enable_thinking
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )

    @torch.inference_mode()
    def generate(self, messages_list, max_new_tokens, batch_size, desc="LM generation"):
        """تولید پاسخ batch‌شده و بازگرداندن خروجی‌ها در ترتیب اولیه."""
        if not messages_list:
            return []
        texts = [self.render(messages) for messages in messages_list]
        tokenized = self.tokenizer(texts, add_special_tokens=False)
        order = sorted(range(len(texts)), key=lambda index: len(tokenized["input_ids"][index]))
        answers = [None] * len(texts)
        total_batches = (len(order) + batch_size - 1) // batch_size
        progress = tqdm(range(0, len(order), batch_size), total=total_batches, desc=desc, unit="batch", leave=False)
        for start in progress:
            indices = order[start:start + batch_size]
            enc = self.tokenizer(
                [texts[index] for index in indices], return_tensors="pt", padding=True,
                pad_to_multiple_of=8, add_special_tokens=False
            ).to(self.device)
            # temperature/top_p/top_k=None مطابق اجرای LIME؛ در greedy تأثیری روی خروجی ندارد.
            generated = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                temperature=None, top_p=None, top_k=None,
            )
            new_tokens = generated[:, enc["input_ids"].shape[1]:]
            decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for original_index, answer in zip(indices, decoded):
                answers[original_index] = answer.strip()
            allocated, reserved = gpu_memory_gb(self.device)
            progress.set_postfix({"done": f"{min(start + len(indices), len(order))}/{len(order)}",
                                  "GPU_alloc_GB": format_number(allocated, 1) if allocated is not None else "CPU"})
        return answers


GemmaGenerator = LMGenerator  # backward-compatible name


# -----------------------------------------------------------------------------
# BLEURT
# -----------------------------------------------------------------------------

def patch_transformers_for_bleurt():
    """افزودن shim موردنیاز bleurt-pytorch برای نسخه‌های جدید Transformers."""
    import transformers.pytorch_utils as pu

    def unsupported(*args, **kwargs):
        raise NotImplementedError("Head pruning is not supported during inference.")

    for name in ("find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(pu, name):
            setattr(pu, name, unsupported)


class BleurtScorer:
    """محاسبه batch‌شده BLEURT بین پاسخ اصلی و پاسخ‌های تغییر‌یافته."""

    def __init__(self, model_name, device, batch_size):
        print_stage("Loading BLEURT")
        patch_transformers_for_bleurt()
        from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = BleurtTokenizer.from_pretrained(model_name)
        self.model = BleurtForSequenceClassification.from_pretrained(model_name).to(device).eval()
        print(f"[BLEURT] model={model_name} | device={device} | batch_size={batch_size}", flush=True)

    @torch.inference_mode()
    def score(self, references, candidates, desc="BLEURT scoring"):
        """محاسبه BLEURT برای تمام جفت‌ها با progress bar داخلی."""
        if len(references) != len(candidates):
            raise ValueError("BLEURT references and candidates must have the same length.")
        scores = []
        total_batches = (len(references) + self.batch_size - 1) // self.batch_size
        progress = tqdm(range(0, len(references), self.batch_size), total=total_batches,
                        desc=desc, unit="batch", leave=False)
        for start in progress:
            end = min(start + self.batch_size, len(references))
            enc = self.tokenizer(
                references[start:end], candidates[start:end], padding="longest",
                truncation=True, max_length=512, return_tensors="pt"
            ).to(self.device)
            batch_scores = self.model(**enc).logits.flatten().float().cpu().tolist()
            scores.extend(batch_scores)
            progress.set_postfix({"scored": f"{len(scores):,}/{len(references):,}"})
        return scores


# -----------------------------------------------------------------------------
# WRACE inference
# -----------------------------------------------------------------------------

@torch.inference_mode()
def predict_wrace(model, samples, device, checkpoint):
    """اجرای SimpleLimeHead روی featureهای cacheشده و بازگرداندن مقیاس ضرایب."""
    lengths = torch.tensor([len(sample["words"]) for sample in samples], dtype=torch.long)
    word_states = torch.cat([sample["word_states"] for sample in samples], dim=0).to(device)
    answer = torch.stack([sample["answer_mean"] for sample in samples], dim=0).to(device)
    example_index = torch.repeat_interleave(torch.arange(len(samples), device=device), lengths.to(device))
    extras = torch.cat([sample["extras"] for sample in samples], dim=0).to(device)
    if checkpoint.get("no_extras", False):
        extras = extras[:, :0]
    else:
        extra_mean = checkpoint["extra_mean"].to(device).float()
        extra_std = checkpoint["extra_std"].to(device).float().clamp(min=1e-6)
        extras = (extras.float() - extra_mean) / extra_std
    with autocast_context(device):
        normalized_predictions = model(word_states, answer, example_index, extras).float()
    results, offset = [], 0
    for sample, length in zip(samples, lengths.tolist()):
        pred = normalized_predictions[offset:offset + length].cpu().numpy()
        results.append(pred * sample["target_rms"])
        offset += length
    return results


# -----------------------------------------------------------------------------
# Ranking methods and perturbation
# -----------------------------------------------------------------------------

def rank_from_scores(scores):
    """مرتب‌سازی نزولی ضرایب علامت‌دار با حفظ ترتیب در حالت تساوی."""
    return np.argsort(-np.asarray(scores), kind="stable").tolist()


def scores_from_ranking(ranking, n_words):
    """تبدیل ranking به score برداری؛ رتبه بهتر امتیاز بزرگ‌تری می‌گیرد."""
    scores = np.empty(n_words, dtype=np.float64)
    for position, index in enumerate(ranking):
        scores[index] = -float(position)
    return scores


def parse_prompt_ranking(response, n_words, max_k):
    """استخراج indexهای JSON و تکمیل ranking با کلمات باقی‌مانده."""
    selected = []
    start = response.find("{")
    if start >= 0:
        try:
            parsed, _ = json.JSONDecoder().raw_decode(response[start:])
            values = parsed.get("indices", [])
            for value in values:
                index = int(value)
                if 0 <= index < n_words and index not in selected and len(selected) < max_k:
                    selected.append(index)
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
            pass
    if not selected:
        match = re.search(r"\[([^\]]*)\]", response)
        if match:
            for value in re.findall(r"\d+", match.group(1)):
                index = int(value)
                if 0 <= index < n_words and index not in selected and len(selected) < max_k:
                    selected.append(index)
    selected_set = set(selected)
    remaining = [index for index in range(n_words) if index not in selected_set]
    return selected + remaining, len(selected)


def make_perturbed_context(words, original_context, ranking, k, mode):
    """ساخت context برای Keep/Remove و حفظ ترتیب اصلی کلمات."""
    selected = set(ranking[:min(k, len(words))])
    if mode == "keep_top_k":
        if len(selected) == len(words):
            return original_context
        return " ".join(word for index, word in enumerate(words) if index in selected)
    return " ".join(word for index, word in enumerate(words) if index not in selected)


# -----------------------------------------------------------------------------
# Regression and ranking fidelity
# -----------------------------------------------------------------------------

def safe_correlation(function, first, second):
    """محاسبه correlation و بازگرداندن NaN برای بردارهای ثابت یا بسیار کوتاه."""
    if len(first) < 2 or np.std(first) == 0 or np.std(second) == 0:
        return np.nan
    result = function(first, second)
    return float(result.statistic if hasattr(result, "statistic") else result[0])


def regression_metrics_for_example(target, prediction):
    """محاسبه معیارهای رگرسیون برای یک نمونه."""
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    error = prediction - target
    mse = float(np.mean(error ** 2))
    variance = np.sum((target - target.mean()) ** 2)
    return {
        "mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(error))),
        "pearson": safe_correlation(pearsonr, target, prediction),
        "spearman": safe_correlation(spearmanr, target, prediction),
        "kendall": safe_correlation(kendalltau, target, prediction),
        "r2": float(1.0 - np.sum(error ** 2) / variance) if variance > 0 else np.nan,
    }


def ranking_metrics_for_example(target_scores, predicted_scores, k):
    """Top-K agreement و NDCG با LIME به‌عنوان مرجع."""
    target_scores = np.asarray(target_scores, dtype=np.float64)
    predicted_scores = np.asarray(predicted_scores, dtype=np.float64)
    n_words = len(target_scores)
    k = min(int(k), n_words)
    if k <= 0:
        return {"precision": np.nan, "recall": np.nan, "f1": np.nan, "ndcg": np.nan, "overlap": 0}
    target_order = rank_from_scores(target_scores)
    predicted_order = rank_from_scores(predicted_scores)
    relevant = set(target_order[:k])
    predicted_top = set(predicted_order[:k])
    overlap = len(relevant & predicted_top)
    precision = overlap / k
    recall = overlap / k
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    relevance = np.asarray([1.0 if idx in relevant else 0.0 for idx in predicted_order[:k]])
    discounts = np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(relevance / discounts))
    idcg = float(np.sum(1.0 / discounts))
    return {"precision": precision, "recall": recall, "f1": f1,
            "ndcg": dcg / idcg if idcg > 0 else np.nan, "overlap": overlap}


# -----------------------------------------------------------------------------
# Cluster bootstrap
# -----------------------------------------------------------------------------

def cluster_bootstrap_ci(values, cluster_ids, n_bootstrap, confidence_level, seed, desc="Bootstrap"):
    """محاسبه میانگین و percentile CI با بازنمونه‌گیری context clusterها."""
    values = np.asarray(values, dtype=np.float64)
    cluster_to_indices = defaultdict(list)
    for index, cluster_id in enumerate(cluster_ids):
        cluster_to_indices[cluster_id].append(index)
    if len(values) == 0 or not cluster_to_indices:
        return {"mean": None, "ci_lower": None, "ci_upper": None, "examples": 0, "context_clusters": 0}
    cluster_sums = np.asarray([values[indices].sum() for indices in cluster_to_indices.values()], dtype=np.float64)
    cluster_counts = np.asarray([len(indices) for indices in cluster_to_indices.values()], dtype=np.float64)
    n_clusters = len(cluster_sums)
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_bootstrap, dtype=np.float64)
    progress = tqdm(range(0, n_bootstrap, 128), desc=desc, unit="chunk", leave=False)
    for start in progress:
        size = min(128, n_bootstrap - start)
        sampled = rng.integers(0, n_clusters, size=(size, n_clusters))
        sums = cluster_sums[sampled].sum(axis=1)
        counts = cluster_counts[sampled].sum(axis=1)
        bootstrap_means[start:start + size] = sums / counts
        progress.set_postfix({"iterations": f"{min(start + size, n_bootstrap):,}/{n_bootstrap:,}",
                              "clusters": n_clusters})
    alpha = (1.0 - confidence_level) / 2.0
    return {
        "mean": float(np.mean(values)),
        "ci_lower": float(np.percentile(bootstrap_means, alpha * 100)),
        "ci_upper": float(np.percentile(bootstrap_means, (1.0 - alpha) * 100)),
        "examples": int(len(values)), "context_clusters": int(n_clusters),
    }


def summarize_values(values, cluster_ids, args, seed, desc="Bootstrap"):
    """ساخت خلاصه آماری و CI برای یک معیار."""
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    if not np.any(valid):
        return {"mean": None, "ci_lower": None, "ci_upper": None, "examples": 0, "context_clusters": 0}
    return cluster_bootstrap_ci(values[valid], np.asarray(cluster_ids)[valid].tolist(),
                                args.bootstrap_samples, args.confidence_level, seed, desc)


# -----------------------------------------------------------------------------
# Evaluation batch
# -----------------------------------------------------------------------------

def evaluate_batch(samples, wrace_model, gemma, bleurt, args, per_example_file, efficiency, batch_number):
    """اجرای تمام روش‌ها و معیارها برای یک batch."""
    methods = ("lime", "prompt", "random", "wrace")
    modes = ("keep_top_k", "remove_top_k")
    records = [sample["record"] for sample in samples]
    words_list = [sample["words"] for sample in samples]
    questions = [record["question"] for record in records]
    original_answers = [record["model_output"] for record in records]
    cluster_ids = [sample["cluster_id"] for sample in samples]

    # WRACE forward pass
    sync_cuda(args.device_obj)
    start = time.perf_counter()
    wrace_predictions = predict_wrace(wrace_model, samples, args.device_obj, args.checkpoint)
    sync_cuda(args.device_obj)
    wrace_seconds = time.perf_counter() - start
    word_count = sum(len(words) for words in words_list)

    sample_rankings, prompt_messages, lime_scores_list = [], [], []
    ranking_metrics_by_method = {method: defaultdict(list) for method in methods}
    regression_by_example = []
    random_ranking_seconds = 0.0

    # LIME, WRACE and Random rankings
    for i, sample in enumerate(samples):
        words, n_words = words_list[i], len(words_list[i])
        lime_scores, wrace_scores = sample["lime_scores"], wrace_predictions[i]
        lime_order, wrace_order = rank_from_scores(lime_scores), rank_from_scores(wrace_scores)
        lime_scores_list.append(lime_scores)
        prompt_text = "\n".join(f"{index}: {word}" for index, word in enumerate(words))
        prompt = (
            "You are analyzing which context words are necessary for a language model to produce its original answer.\n\n"
            f"Question:\n{questions[i]}\n\nOriginal model answer:\n{original_answers[i]}\n\n"
            f"Context words with zero-based indices:\n{prompt_text}\n\n"
            f"Select the {min(max(args.k_values), n_words)} most important words for preserving the original answer. "
            'Rank them from most important to least important. Return ONLY this JSON format: '
            '{"indices": [index_1, index_2, ...]}. Do not include explanations.'
        )
        prompt_messages.append(user_message(prompt, args.prompt_format))

        random_start = time.perf_counter()
        random_rankings = []
        for repeat in range(args.random_repeats):
            rng = np.random.default_rng(args.seed + sample["index"] * 100003 + repeat)
            random_rankings.append(rng.permutation(n_words).tolist())
        random_ranking_seconds += time.perf_counter() - random_start

        sample_rankings.append({"lime": lime_order, "wrace": wrace_order, "random": random_rankings})
        regression_by_example.append(regression_metrics_for_example(lime_scores, wrace_scores))
        for method in ("lime", "wrace"):
            ranking = sample_rankings[-1][method]
            for k in args.k_values:
                ranking_metrics_by_method[method][k].append(
                    ranking_metrics_for_example(lime_scores, scores_from_ranking(ranking, n_words), k)
                )
        for k in args.k_values:
            random_metrics = [ranking_metrics_for_example(lime_scores, scores_from_ranking(ranking, n_words), k)
                              for ranking in random_rankings]
            ranking_metrics_by_method["random"][k].append({
                metric_name: float(np.mean([metric[metric_name] for metric in random_metrics
                                            if np.isfinite(metric[metric_name])]))
                if any(np.isfinite(metric[metric_name]) for metric in random_metrics) else np.nan
                for metric_name in ("precision", "recall", "f1", "ndcg", "overlap")
            })

    # Prompt ranking
    sync_cuda(args.device_obj)
    start = time.perf_counter()
    prompt_responses = gemma.generate(prompt_messages, args.prompt_max_new_tokens, args.gen_batch,
                                      desc=f"Prompt ranking B{batch_number}")
    sync_cuda(args.device_obj)
    prompt_seconds = time.perf_counter() - start
    prompt_valid_counts, prompt_rankings = [], []
    for i, response in enumerate(prompt_responses):
        ranking, valid_count = parse_prompt_ranking(response, len(words_list[i]), max(args.k_values))
        prompt_rankings.append(ranking)
        prompt_valid_counts.append(valid_count)
        for k in args.k_values:
            ranking_metrics_by_method["prompt"][k].append(
                ranking_metrics_for_example(lime_scores_list[i], scores_from_ranking(ranking, len(ranking)), k)
            )

    # Keep/Remove candidate contexts
    tasks = []
    for i, sample in enumerate(samples):
        words, original_context = words_list[i], records[i]["context"]
        rankings = {
            "lime": [sample_rankings[i]["lime"]], "prompt": [prompt_rankings[i]],
            "wrace": [sample_rankings[i]["wrace"]], "random": sample_rankings[i]["random"],
        }
        for method in methods:
            for repeat, ranking in enumerate(rankings[method]):
                for k in args.k_values:
                    for mode in modes:
                        context = make_perturbed_context(words, original_context, ranking, k, mode)
                        tasks.append({"sample_index": i, "method": method, "repeat": repeat,
                                      "k": k, "mode": mode, "context": context})

    unique_contexts = {}
    for task in tasks:
        key = (task["sample_index"], task["context"])
        unique_contexts.setdefault(key, task["context"])
    unique_keys = list(unique_contexts.keys())
    pending_keys = [key for key in unique_keys if unique_contexts[key] != records[key[0]]["context"]]
    candidate_messages = [
        candidate_message(unique_contexts[key], questions[key[0]], args.prompt_format, args.candidate_prompt)
        for key in pending_keys
    ]

    sync_cuda(args.device_obj)
    start = time.perf_counter()
    generated_answers = gemma.generate(candidate_messages, args.max_new_tokens, args.gen_batch,
                                       desc=f"Candidate generation B{batch_number}")
    sync_cuda(args.device_obj)
    candidate_generation_seconds = time.perf_counter() - start

    answer_by_key = {
        key: original_answers[key[0]] for key in unique_keys
        if unique_contexts[key] == records[key[0]]["context"]
    }
    answer_by_key.update(dict(zip(pending_keys, generated_answers)))

    # BLEURT on unique candidate contexts
    references = [original_answers[key[0]] for key in unique_keys]
    candidates = [answer_by_key[key] for key in unique_keys]
    sync_cuda(args.device_obj)
    start = time.perf_counter()
    unique_scores = bleurt.score(references, candidates, desc=f"Candidate BLEURT B{batch_number}")
    sync_cuda(args.device_obj)
    bleurt_seconds = time.perf_counter() - start
    score_by_key = dict(zip(unique_keys, unique_scores))

    # Full-context BLEURT baseline
    sync_cuda(args.device_obj)
    start = time.perf_counter()
    baseline_bleurt = bleurt.score(original_answers, original_answers, desc=f"Baseline BLEURT B{batch_number}")
    sync_cuda(args.device_obj)
    baseline_bleurt_seconds = time.perf_counter() - start

    # Aggregate candidate results per sample
    per_sample_values = []
    sample_progress = tqdm(enumerate(samples), total=len(samples), desc=f"Saving batch {batch_number}", unit="sample", leave=False)
    for i, sample in sample_progress:
        accum = {
            method: {mode: {str(k): {"bleurt": [], "em": [], "f1": [], "answers": []} for k in args.k_values}
                     for mode in modes}
            for method in methods
        }
        for task in tasks:
            if task["sample_index"] != i:
                continue
            key = (i, task["context"])
            answer, score = answer_by_key[key], float(score_by_key[key])
            em, f1 = answer_quality(answer, records[i].get("gold_answers", []))
            entry = accum[task["method"]][task["mode"]][str(task["k"])]
            entry["bleurt"].append(score)
            entry["em"].append(em)
            entry["f1"].append(f1)
            entry["answers"].append(answer)

        finalized = {method: {mode: {} for mode in modes} for method in methods}
        for method in methods:
            for mode in modes:
                for k in args.k_values:
                    entry = accum[method][mode][str(k)]
                    if not entry["bleurt"]:
                        raise RuntimeError(f"No candidate result for sample={records[i]['id']}, method={method}, mode={mode}, k={k}")
                    finalized[method][mode][str(k)] = {
                        "bleurt": float(np.mean(entry["bleurt"])), "em": float(np.mean(entry["em"])),
                        "f1": float(np.mean(entry["f1"])), "answers": entry["answers"],
                    }

        baseline_em, baseline_f1 = answer_quality(original_answers[i], records[i].get("gold_answers", []))
        sample_result = {
            "id": records[i]["id"], "context_cluster": cluster_ids[i], "question": questions[i],
            "reference_answer": original_answers[i], "gold_answers": records[i].get("gold_answers", []),
            "baseline": {"bleurt_self": float(baseline_bleurt[i]), "em": baseline_em, "f1": baseline_f1},
            "lime_time_sec": records[i].get("lime_time_sec"),
            "wrace_ranking": sample_rankings[i]["wrace"], "lime_ranking": sample_rankings[i]["lime"],
            "prompt_ranking": prompt_rankings[i], "prompt_valid_indices": prompt_valid_counts[i],
            "prompt_raw_output": prompt_responses[i],
            "random_rankings": [ranking[:max(args.k_values)] for ranking in sample_rankings[i]["random"]],
            "wrace_scores": wrace_predictions[i].tolist(), "lime_scores": lime_scores_list[i].tolist(),
            "regression_metrics": regression_by_example[i],
            "ranking_metrics": {
                method: {str(k): ranking_metrics_by_method[method][k][i] for k in args.k_values}
                for method in methods
            },
            "scores": {
                method: {
                    mode: {k: {key: value for key, value in metrics.items() if key != "answers"}
                           for k, metrics in finalized[method][mode].items()}
                    for mode in modes
                }
                for method in methods
            },
        }
        if "distractor" in records[i]:
            sample_result["distractor"] = records[i]["distractor"]
        if args.save_candidate_answers:
            sample_result["candidate_answers"] = {
                method: {mode: {k: metrics["answers"] for k, metrics in finalized[method][mode].items()}
                         for mode in modes}
                for method in methods
            }
        per_example_file.write(json.dumps(json_safe(sample_result), ensure_ascii=False) + "\n")
        per_example_file.flush()

        summary_scores = {
            method: {
                mode: {k: {metric: finalized[method][mode][k][metric] for metric in ("bleurt", "em", "f1")}
                       for k in finalized[method][mode]}
                for mode in modes
            }
            for method in methods
        }
        per_sample_values.append({
            "cluster_id": cluster_ids[i], "lime_scores": lime_scores_list[i].tolist(),
            "wrace_scores": wrace_predictions[i].tolist(), "baseline_bleurt": float(baseline_bleurt[i]),
            "baseline_em": baseline_em, "baseline_f1": baseline_f1,
            "lime_time_sec": records[i].get("lime_time_sec"),
            "wrace_time_sec": wrace_seconds / len(samples),
            "prompt_time_sec": prompt_seconds / len(samples),
            "random_time_sec": random_ranking_seconds / len(samples),
            "scores": summary_scores, "regression": regression_by_example[i],
            "ranking": {method: {k: ranking_metrics_by_method[method][k][i] for k in args.k_values}
                        for method in methods},
        })
        sample_progress.set_postfix({"id": records[i]["id"], "prompt_valid": prompt_valid_counts[i],
                                     "words": len(words_list[i])})

    efficiency["wrace_inference_seconds"] += wrace_seconds
    efficiency["prompt_ranking_seconds"] += prompt_seconds
    efficiency["random_ranking_seconds"] += random_ranking_seconds
    efficiency["candidate_generation_seconds"] += candidate_generation_seconds
    efficiency["candidate_bleurt_seconds"] += bleurt_seconds
    efficiency["baseline_bleurt_seconds"] += baseline_bleurt_seconds
    efficiency["unique_candidate_count"] += len(unique_keys)
    efficiency["generated_candidate_count"] += len(pending_keys)
    efficiency["word_count"] += word_count
    efficiency["prompt_valid_indices"] += sum(prompt_valid_counts)
    efficiency["prompt_requested_indices"] += sum(min(max(args.k_values), len(words)) for words in words_list)
    allocated, reserved = gpu_memory_gb(args.device_obj)
    print(f"[batch {batch_number}] samples={len(samples)} | words={word_count:,} | "
          f"WRACE={wrace_seconds:.2f}s | Prompt={prompt_seconds:.2f}s | "
          f"candidates={len(unique_keys):,} (generated={len(pending_keys):,}) | "
          f"BLEURT={bleurt_seconds:.2f}s | GPU allocated/reserved="
          f"{format_number(allocated, 2)}/{format_number(reserved, 2)} GB", flush=True)
    return per_sample_values


# -----------------------------------------------------------------------------
# Aggregate summaries
# -----------------------------------------------------------------------------

def summarize_regression(all_samples, args):
    """محاسبه micro و macro regression metrics و CI."""
    metric_names = ("mse", "rmse", "mae", "pearson", "spearman", "kendall", "r2")
    clusters = [sample["cluster_id"] for sample in all_samples]
    result = {"macro_per_example": {}, "pooled_words": {}}
    for metric_index, metric in enumerate(tqdm(metric_names, desc="Regression bootstrap", unit="metric")):
        values = np.asarray([sample["regression"][metric] for sample in all_samples], dtype=np.float64)
        valid = np.isfinite(values)
        result["macro_per_example"][metric] = summarize_values(
            values[valid], np.asarray(clusters)[valid].tolist(), args, args.seed + metric_index,
            desc=f"Bootstrap regression {metric}"
        )
    target_all = np.concatenate([np.asarray(sample["lime_scores"], dtype=np.float64) for sample in all_samples])
    prediction_all = np.concatenate([np.asarray(sample["wrace_scores"], dtype=np.float64) for sample in all_samples])
    error = prediction_all - target_all
    variance = np.sum((target_all - target_all.mean()) ** 2)
    result["pooled_words"] = {
        "mse": float(np.mean(error ** 2)), "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "pearson": safe_correlation(pearsonr, target_all, prediction_all),
        "spearman": safe_correlation(spearmanr, target_all, prediction_all),
        "kendall": safe_correlation(kendalltau, target_all, prediction_all),
        "r2": float(1.0 - np.sum(error ** 2) / variance) if variance > 0 else np.nan,
        "words": int(len(target_all)),
    }
    return result


def summarize_ranking(all_samples, args):
    """محاسبه میانگین و cluster-bootstrap CI برای ranking هر روش."""
    methods, metrics = ("lime", "prompt", "random", "wrace"), ("precision", "recall", "f1", "ndcg", "overlap")
    result = {}
    for method_index, method in enumerate(methods):
        result[method] = {}
        for k in args.k_values:
            result[method][str(k)] = {}
            values_for_k = [sample["ranking"][method][k] for sample in all_samples]
            clusters = [sample["cluster_id"] for sample in all_samples]
            for metric_index, metric in enumerate(metrics):
                values = np.asarray([item[metric] for item in values_for_k], dtype=np.float64)
                valid = np.isfinite(values)
                result[method][str(k)][metric] = summarize_values(
                    values[valid], np.asarray(clusters)[valid].tolist(), args,
                    args.seed + method_index * 100 + int(k) + metric_index,
                    desc=f"Bootstrap ranking {method} K={k} {metric}"
                )
    return result


def summarize_performance(all_samples, args):
    """محاسبه BLEURT، Sufficiency، Comprehensiveness، EM، F1 و paired delta."""
    methods, modes = ("lime", "prompt", "random", "wrace"), ("keep_top_k", "remove_top_k")
    clusters = [sample["cluster_id"] for sample in all_samples]
    baseline_bleurt = np.asarray([sample["baseline_bleurt"] for sample in all_samples])
    summary = {
        "baseline": {
            "bleurt_self": summarize_values(baseline_bleurt, clusters, args, args.seed + 1, "Bootstrap baseline BLEURT"),
            "em": summarize_values([sample["baseline_em"] for sample in all_samples], clusters, args, args.seed + 2, "Bootstrap baseline EM"),
            "f1": summarize_values([sample["baseline_f1"] for sample in all_samples], clusters, args, args.seed + 3, "Bootstrap baseline F1"),
        },
        "methods": {},
    }
    jobs = len(methods) * len(modes) * len(args.k_values)
    progress = tqdm(total=jobs, desc="Performance summaries", unit="setting")
    for method_index, method in enumerate(methods):
        summary["methods"][method] = {}
        for mode in modes:
            summary["methods"][method][mode] = {}
            for k in args.k_values:
                scores = np.asarray([sample["scores"][method][mode][str(k)]["bleurt"] for sample in all_samples])
                em = np.asarray([sample["scores"][method][mode][str(k)]["em"] for sample in all_samples])
                f1 = np.asarray([sample["scores"][method][mode][str(k)]["f1"] for sample in all_samples])
                score_stats = summarize_values(scores, clusters, args, args.seed + method_index * 100 + k,
                                               f"Bootstrap {method} {mode} K={k} BLEURT")
                em_stats = summarize_values(em, clusters, args, args.seed + method_index * 100 + k + 1,
                                            f"Bootstrap {method} {mode} K={k} EM")
                f1_stats = summarize_values(f1, clusters, args, args.seed + method_index * 100 + k + 2,
                                            f"Bootstrap {method} {mode} K={k} F1")
                sufficiency = baseline_bleurt - scores if mode == "keep_top_k" else None
                comprehensiveness = baseline_bleurt - scores if mode == "remove_top_k" else None
                suff_stats = summarize_values(sufficiency, clusters, args, args.seed + 500 + k,
                                              f"Bootstrap {method} K={k} sufficiency") if sufficiency is not None else None
                comp_stats = summarize_values(comprehensiveness, clusters, args, args.seed + 600 + k,
                                               f"Bootstrap {method} K={k} comprehensiveness") if comprehensiveness is not None else None
                lime_scores = np.asarray([sample["scores"]["lime"][mode][str(k)]["bleurt"] for sample in all_samples])
                delta_stats = summarize_values(scores - lime_scores, clusters, args,
                                                args.seed + 700 + method_index * 100 + k,
                                                f"Bootstrap {method} {mode} K={k} delta vs LIME")
                summary["methods"][method][mode][str(k)] = {
                    "bleurt": score_stats, "sufficiency": suff_stats, "comprehensiveness": comp_stats,
                    "exact_match": em_stats, "token_f1": f1_stats,
                    "paired_bleurt_difference_vs_lime": delta_stats,
                }
                progress.update(1)
    progress.close()
    return summary


def summarize_efficiency(all_samples, efficiency, total_elapsed, peak_allocated_gb, peak_reserved_gb,
                         model_load_allocated_gb, model_load_reserved_gb):
    """خلاصه زمان‌ها، throughput، حافظه GPU و speedup توصیفی."""
    def finite_mean(values):
        values = [float(value) for value in values if value is not None and np.isfinite(value)]
        return float(np.mean(values)) if values else None

    lime_times = [sample["lime_time_sec"] for sample in all_samples]
    wrace_times = [sample["wrace_time_sec"] for sample in all_samples]
    prompt_times = [sample["prompt_time_sec"] for sample in all_samples]
    random_times = [sample["random_time_sec"] for sample in all_samples]
    lime_mean, wrace_mean, prompt_mean = finite_mean(lime_times), finite_mean(wrace_times), finite_mean(prompt_times)
    valid_lime = [value for value in lime_times if value is not None and np.isfinite(value)]
    return {
        "examples": len(all_samples),
        "lime_explanation_time_sec": {
            "mean": lime_mean, "median": float(np.median(valid_lime)) if valid_lime else None,
            "valid_examples": len(valid_lime),
        },
        "wrace_inference_total_seconds": efficiency["wrace_inference_seconds"],
        "prompt_ranking_total_seconds": efficiency["prompt_ranking_seconds"],
        "random_ranking_total_seconds": efficiency["random_ranking_seconds"],
        "wrace_inference_only_sec_per_example": wrace_mean,
        "prompt_ranking_sec_per_example": prompt_mean,
        "random_ranking_sec_per_example": finite_mean(random_times),
        "lime_full_explanation_time_divided_by_wrace_head_only_time_not_end_to_end_speedup":
            lime_mean / wrace_mean if lime_mean is not None and wrace_mean and wrace_mean > 0 else None,
        "prompt_speedup_vs_lime_explanation_stage":
            lime_mean / prompt_mean if lime_mean is not None and prompt_mean and prompt_mean > 0 else None,
        "candidate_generation_seconds": efficiency["candidate_generation_seconds"],
        "candidate_bleurt_seconds": efficiency["candidate_bleurt_seconds"],
        "baseline_bleurt_seconds": efficiency["baseline_bleurt_seconds"],
        "unique_candidate_contexts": int(efficiency["unique_candidate_count"]),
        "generated_candidate_contexts": int(efficiency["generated_candidate_count"]),
        "candidate_generation_throughput_per_sec":
            efficiency["generated_candidate_count"] / efficiency["candidate_generation_seconds"]
            if efficiency["candidate_generation_seconds"] > 0 else None,
        "total_evaluation_minutes": total_elapsed / 60,
        "gpu_model_load_allocated_gb": model_load_allocated_gb,
        "gpu_model_load_reserved_gb": model_load_reserved_gb,
        "gpu_peak_allocated_gb": peak_allocated_gb,
        "gpu_peak_reserved_gb": peak_reserved_gb,
        "total_context_words": int(efficiency["word_count"]),
        "prompt_valid_indices": int(efficiency["prompt_valid_indices"]),
        "prompt_requested_indices": int(efficiency["prompt_requested_indices"]),
        "prompt_valid_index_rate": efficiency["prompt_valid_indices"] / efficiency["prompt_requested_indices"]
        if efficiency["prompt_requested_indices"] else None,
        "timing_note": (
            "WRACE time measures only SimpleLimeHead inference on precomputed model features and excludes "
            "feature extraction. LIME time is lime_time_sec from JSONL. Their ratio is descriptive, not "
            "end-to-end speedup. Candidate generation and BLEURT are shared evaluation costs."
        ),
    }


# -----------------------------------------------------------------------------
# Save reports and terminal summaries
# -----------------------------------------------------------------------------

def save_performance_csv(performance, output_path, k_values):
    """ذخیره جدول طولی معیارهای Keep/Remove در CSV."""
    rows = []
    for method, modes in performance["methods"].items():
        for mode, k_results in modes.items():
            for k in k_values:
                result = k_results[str(k)]
                row = {"method": method, "mode": mode, "k": k}
                for metric in ("bleurt", "sufficiency", "comprehensiveness", "exact_match",
                               "token_f1", "paired_bleurt_difference_vs_lime"):
                    stats = result[metric]
                    for suffix, key in (("mean", "mean"), ("ci_lower", "ci_lower"), ("ci_upper", "ci_upper")):
                        row[f"{metric}_{suffix}"] = stats[key] if stats is not None else None
                rows.append(row)
    if not rows:
        raise RuntimeError("No performance rows available to save.")
    with open(output_path, "w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_performance(performance, args):
    """نمایش کامل نتایج Keep/Remove، CI، Sufficiency و Comprehensiveness."""
    print_stage("FINAL KEEP / REMOVE RESULTS")
    baseline = performance["baseline"]
    for metric, label in (("bleurt_self", "Full-context BLEURT"), ("em", "Full-context EM"),
                          ("f1", "Full-context Token F1")):
        stats = baseline[metric]
        print(f"{label:<24}: mean={format_number(stats['mean'])} | "
              f"95% CI=[{format_number(stats['ci_lower'])}, {format_number(stats['ci_upper'])}]")
    for mode in ("keep_top_k", "remove_top_k"):
        print(f"\n{mode.upper()}")
        print("-" * 145)
        print(f"{'Method':<9} {'K':>4} {'BLEURT':>9} {'95% CI':>23} {'EM':>8} {'F1':>8} "
              f"{'Suff.':>9} {'Comp.':>9} {'Delta vs LIME':>14}")
        for method in ("lime", "prompt", "random", "wrace"):
            for k in args.k_values:
                row = performance["methods"][method][mode][str(k)]
                ci = f"[{format_number(row['bleurt']['ci_lower'])}, {format_number(row['bleurt']['ci_upper'])}]"
                suff = row["sufficiency"]["mean"] if row["sufficiency"] else None
                comp = row["comprehensiveness"]["mean"] if row["comprehensiveness"] else None
                print(f"{method:<9} {k:>4} {format_number(row['bleurt']['mean']):>9} {ci:>23} "
                      f"{format_number(row['exact_match']['mean']):>8} {format_number(row['token_f1']['mean']):>8} "
                      f"{format_number(suff):>9} {format_number(comp):>9} "
                      f"{format_number(row['paired_bleurt_difference_vs_lime']['mean']):>14}")


def print_efficiency(efficiency):
    """نمایش کامل گزارش efficiency و حافظه."""
    print_stage("EFFICIENCY AND GPU MEMORY")
    for key, value in efficiency.items():
        print(f"{key:<68}: {value}")


# -----------------------------------------------------------------------------
# Argument resolution
# -----------------------------------------------------------------------------

def resolve_arguments(parser, args):
    """Fill every derived path / format from --model_name unless given explicitly."""
    if args.model_name is None and args.gemma_model:
        args.model_name = os.path.basename(os.path.normpath(args.gemma_model))

    needs_name = any(
        getattr(args, key) is None
        for key in ("test_jsonl", "cache_dir", "wrace_checkpoint", "output_dir", "gemma_model")
    )
    if needs_name and not args.model_name:
        parser.error(
            "Give --model_name (e.g. gemma3-1b, qwen25-05b, qwen3-06b), or pass --test_jsonl, "
            "--cache_dir, --wrace_checkpoint, --output_dir and --gemma_model explicitly."
        )

    model_dir = os.path.join(args.base_dir, args.model_name or "")
    if args.test_jsonl is None:
        args.test_jsonl = os.path.join(model_dir, "lime_scores", "validation.jsonl")
    if args.cache_dir is None:
        args.cache_dir = os.path.join(model_dir, "feature_cache")
    if args.wrace_checkpoint is None:
        args.wrace_checkpoint = os.path.join(model_dir, "lime_regressor_v2", "best_model.pt")
    if args.output_dir is None:
        args.output_dir = os.path.join(model_dir, "essential_evaluation")
    if args.gemma_model is None:
        candidate = os.path.join(args.models_dir, args.model_name)
        # --models_dir may already point at the model folder itself
        if not os.path.isdir(candidate) and os.path.isfile(os.path.join(args.models_dir, "config.json")):
            candidate = args.models_dir
        args.gemma_model = candidate

    label = f"{args.model_name or ''} {args.gemma_model}".lower()

    # Chat-message format.
    if args.model_type == "auto":
        if "gemma" in label:
            args.prompt_format = "gemma"
        elif "qwen" in label:
            args.prompt_format = "qwen"
        else:
            parser.error("Could not infer the model type; pass --model_type gemma or qwen.")
    else:
        args.prompt_format = args.model_type

    # enable_thinking: must be identical to the value used in the LIME run.
    if args.enable_thinking == "auto":
        args.enable_thinking_value = False if "qwen3" in label else None
    else:
        args.enable_thinking_value = {"default": None, "true": True, "false": False}[args.enable_thinking]


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Essential evaluation of WRACE against LIME, Prompt and Random")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Model folder name under --base_dir (gemma3-1b, qwen25-05b, qwen3-06b). "
                             "Derives all paths and the chat format.")
    parser.add_argument("--model_type", type=str, default="auto", choices=["auto", "gemma", "qwen"],
                        help="Chat-message format; auto infers it from the model name.")
    parser.add_argument("--enable_thinking", type=str, default="auto",
                        choices=["auto", "default", "true", "false"],
                        help="Forwarded to apply_chat_template. auto = False for Qwen3 only, nothing otherwise. "
                             "Must match the LIME run.")
    parser.add_argument("--candidate_prompt", type=str, default="lime", choices=["lime", "legacy"],
                        help="lime = exact create_prompt of the LIME run; legacy = old one-line prompt.")
    parser.add_argument("--base_dir", type=str, default=DEFAULT_BASE_DIR)
    parser.add_argument("--models_dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--test_jsonl", type=str, default=None)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--cache_split", type=str, default="test", choices=["test", "validation"])
    parser.add_argument("--wrace_checkpoint", type=str, default=None)
    parser.add_argument("--gemma_model", "--model", dest="gemma_model", type=str, default=None,
                        help="Explicit model path (default: <models_dir>/<model_name>).")
    parser.add_argument("--bleurt_model", type=str, default="lucadiliello/BLEURT-20-D12")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--prompt_max_new_tokens", type=int, default=128)
    parser.add_argument("--k_values", type=str, default="1,2,4,8,16,32")
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--gen_batch", type=int, default=512)
    parser.add_argument("--bleurt_batch_size", type=int, default=512)
    parser.add_argument("--random_repeats", type=int, default=5)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--confidence_level", type=float, default=0.95)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_candidate_answers", action="store_true")
    parser.add_argument("--allow_missing_cache", action="store_true",
                        help="Allow evaluation on the matched subset when some JSONL IDs are absent from cache.")
    args = parser.parse_args()

    try:
        args.k_values = sorted(set(int(value.strip()) for value in args.k_values.split(",") if value.strip()))
    except ValueError as exc:
        parser.error(f"--k_values must be comma-separated positive integers: {exc}")
    if not args.k_values or any(value <= 0 for value in args.k_values):
        parser.error("--k_values must contain positive integers.")
    if args.random_repeats < 1 or args.eval_batch_size < 1 or args.gen_batch < 1 or args.bleurt_batch_size < 1:
        parser.error("Batch sizes and --random_repeats must be positive.")
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap_samples must be at least 100.")
    if not 0 < args.confidence_level < 1:
        parser.error("--confidence_level must be between 0 and 1.")
    if args.start < 0 or (args.max_examples is not None and args.max_examples < 1):
        parser.error("--start must be non-negative and --max_examples must be positive.")

    resolve_arguments(parser, args)

    if args.device == "cuda":
        args.device = "cuda:0"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warning] CUDA requested but unavailable; falling back to CPU.", flush=True)
        args.device = "cpu"
    if args.device.startswith("cuda"):
        try:
            device_index = int(args.device.split(":")[1])
        except (IndexError, ValueError):
            parser.error("--device must be cpu, cuda, or cuda:N.")
        if device_index >= torch.cuda.device_count():
            parser.error(f"Requested {args.device}, but only {torch.cuda.device_count()} CUDA device(s) are visible.")
    args.device_obj = torch.device(args.device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.output_dir, exist_ok=True)

    run_start_time = time.perf_counter()
    print_stage("WRACE FINAL EVALUATION CONFIGURATION")
    print(f"Device: {args.device}")
    print(f"Model name: {args.model_name} | path: {args.gemma_model}")
    print(f"Chat format: {args.prompt_format} | enable_thinking: {args.enable_thinking_value} "
          f"(must match the LIME run) | candidate prompt: {args.candidate_prompt}")
    print(f"JSONL: {args.test_jsonl}")
    print(f"Feature cache: {args.cache_dir}/{args.cache_split}")
    print(f"Checkpoint: {args.wrace_checkpoint}")
    print(f"Output directory: {args.output_dir}")
    print(f"K values: {args.k_values} | eval_batch_size={args.eval_batch_size} | "
          f"gen_batch={args.gen_batch} | BLEURT batch={args.bleurt_batch_size}")
    if args.device_obj.type == "cuda":
        torch.cuda.set_device(args.device_obj)
        print(f"GPU: {torch.cuda.get_device_name(args.device_obj)} | "
              f"BF16 supported={torch.cuda.is_bf16_supported()}", flush=True)

    # Load dataset and checkpoint
    print_stage("Loading validation data and WRACE checkpoint")
    dataset = SQuADEvaluationDataset(args.test_jsonl, args.cache_dir, args.cache_split, args.allow_missing_cache)
    if args.start >= len(dataset):
        raise ValueError(f"--start={args.start} is outside matched dataset size={len(dataset)}.")
    selected_count = len(dataset) - args.start
    if args.max_examples is not None:
        selected_count = min(selected_count, args.max_examples)
    if selected_count <= 0:
        raise ValueError("No evaluation examples selected.")
    checkpoint = torch.load(args.wrace_checkpoint, map_location="cpu", weights_only=True)
    args.checkpoint = checkpoint
    first_sample = dataset[args.start]

    checkpoint_model = checkpoint.get("model_name")
    if checkpoint_model and args.model_name and checkpoint_model != args.model_name:
        print(f"[warning] checkpoint was trained for model '{checkpoint_model}' but evaluating '{args.model_name}'.",
              flush=True)
    checkpoint_hidden = checkpoint.get("lm_hidden_size")
    if checkpoint_hidden and int(checkpoint_hidden) != int(first_sample["word_states"].shape[-1]):
        raise RuntimeError(
            f"Checkpoint hidden size {checkpoint_hidden} != cached feature size "
            f"{int(first_sample['word_states'].shape[-1])}: checkpoint and feature cache come from different models."
        )

    wrace_model = SimpleLimeHead(
        gemma_hidden_size=int(first_sample["word_states"].shape[-1]),
        num_layers=int(first_sample["word_states"].shape[1]),
        num_extra=0 if checkpoint.get("no_extras", False) else len(checkpoint["extra_names"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint.get("dropout", 0.3)),
        use_states=bool(checkpoint.get("use_states", True)),
    ).to(args.device_obj).eval()
    wrace_model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    # Verify metadata for every non-empty cache shard, not only the first one.
    if list(checkpoint.get("selected_layers", [])):
        for metadata in tqdm(dataset.cache_metadata, desc="Checking cache/checkpoint metadata", unit="shard"):
            if list(checkpoint["selected_layers"]) != metadata["selected_layers"]:
                raise RuntimeError(f"Checkpoint selected_layers mismatch in shard: {metadata['path']}")
            if not checkpoint.get("no_extras", False) and list(checkpoint["extra_names"]) != metadata["extra_names"]:
                raise RuntimeError(f"Checkpoint extra_names mismatch in shard: {metadata['path']}")
    if not checkpoint.get("no_extras", False):
        expected_extras = len(checkpoint["extra_names"])
        if first_sample["extras"].shape[-1] != expected_extras:
            raise RuntimeError(f"Feature-cache extras={first_sample['extras'].shape[-1]} but checkpoint expects {expected_extras}.")
    print(f"[WRACE] checkpoint epoch={checkpoint.get('epoch')} | "
          f"best_monitor={checkpoint.get('best_monitor')} | select_metric={checkpoint.get('select_metric')}", flush=True)

    # Load generation and scoring models
    gemma = LMGenerator(args.gemma_model, args.device_obj, enable_thinking=args.enable_thinking_value)
    bleurt = BleurtScorer(args.bleurt_model, args.device_obj, args.bleurt_batch_size)
    model_load_allocated_gb, model_load_reserved_gb = gpu_memory_gb(args.device_obj)
    if args.device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device_obj)

    # Save run configuration
    config = vars(args).copy()
    config.pop("device_obj", None)
    config.pop("checkpoint", None)
    config["enable_thinking_resolved"] = args.enable_thinking_value
    config.pop("enable_thinking_value", None)
    config["k_values"] = args.k_values
    config["wrace_checkpoint_epoch"] = checkpoint.get("epoch")
    config["wrace_best_monitor"] = checkpoint.get("best_monitor")
    config["wrace_select_metric"] = checkpoint.get("select_metric")
    config["matched_dataset_size"] = len(dataset)
    config["selected_evaluation_examples"] = selected_count
    config["ranking_definition"] = "descending signed LIME/WRACE weights; not absolute values"
    with open(os.path.join(args.output_dir, "run_config.json"), "w", encoding="utf-8") as target:
        json.dump(json_safe(config), target, ensure_ascii=False, indent=2)

    efficiency = {
        "wrace_inference_seconds": 0.0, "prompt_ranking_seconds": 0.0,
        "random_ranking_seconds": 0.0, "candidate_generation_seconds": 0.0,
        "candidate_bleurt_seconds": 0.0, "baseline_bleurt_seconds": 0.0,
        "unique_candidate_count": 0, "generated_candidate_count": 0,
        "word_count": 0, "prompt_valid_indices": 0, "prompt_requested_indices": 0,
    }
    all_samples = []
    results_path = os.path.join(args.output_dir, "per_example_results.jsonl")
    total_batches = (selected_count + args.eval_batch_size - 1) // args.eval_batch_size
    evaluation_start = time.perf_counter()

    with open(results_path, "w", encoding="utf-8") as per_example_file:
        batches = iter_batches(dataset, args.start, args.max_examples, args.eval_batch_size)
        progress = tqdm(batches, total=total_batches, desc="Full test evaluation", unit="batch")
        for batch_number, batch in enumerate(progress, 1):
            batch_results = evaluate_batch(batch, wrace_model, gemma, bleurt, args,
                                           per_example_file, efficiency, batch_number)
            all_samples.extend(batch_results)
            elapsed = time.perf_counter() - evaluation_start
            allocated, reserved = gpu_memory_gb(args.device_obj)
            progress.set_postfix({
                "examples": f"{len(all_samples):,}/{selected_count:,}",
                "elapsed_min": f"{elapsed / 60:.1f}",
                "GPU_GB": f"{format_number(allocated, 1)}/{format_number(reserved, 1)}",
            })

    evaluation_elapsed = time.perf_counter() - evaluation_start
    if not all_samples:
        raise RuntimeError("Evaluation produced no samples; no reports can be generated.")
    peak_allocated_gb = torch.cuda.max_memory_allocated(args.device_obj) / 1024**3 if args.device_obj.type == "cuda" else None
    peak_reserved_gb = torch.cuda.max_memory_reserved(args.device_obj) / 1024**3 if args.device_obj.type == "cuda" else None

    # Aggregate metrics with progress bars
    print_stage("Computing final metrics and cluster-bootstrap confidence intervals")
    performance = summarize_performance(all_samples, args)
    regression = summarize_regression(all_samples, args)
    ranking = summarize_ranking(all_samples, args)
    efficiency_report = summarize_efficiency(
        all_samples, efficiency, evaluation_elapsed, peak_allocated_gb, peak_reserved_gb,
        model_load_allocated_gb, model_load_reserved_gb
    )

    summary = {
        "evaluation_protocol": "Validation split used only as final test",
        "model_name": args.model_name, "prompt_format": args.prompt_format,
        "candidate_prompt": args.candidate_prompt,
        "enable_thinking": args.enable_thinking_value,
        "methods": ["lime", "prompt", "random", "wrace"],
        "k_values": args.k_values, "random_repeats": args.random_repeats,
        "confidence_level": args.confidence_level, "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_unit": "normalized context paragraph",
        "test_examples": len(all_samples), "performance": performance,
        "regression_fidelity": regression, "ranking_fidelity": ranking, "efficiency": efficiency_report,
    }
    output_files = {
        "summary.json": summary, "regression_fidelity.json": regression,
        "ranking_fidelity.json": ranking, "efficiency.json": efficiency_report,
    }
    print_stage("Saving reports")
    for filename, content in tqdm(output_files.items(), desc="Writing JSON reports", unit="file"):
        path = os.path.join(args.output_dir, filename)
        with open(path, "w", encoding="utf-8") as target:
            json.dump(json_safe(content), target, ensure_ascii=False, indent=2)
        print(f"[saved] {path}", flush=True)

    performance_csv = os.path.join(args.output_dir, "performance.csv")
    save_performance_csv(performance, performance_csv, args.k_values)
    print(f"[saved] {performance_csv}", flush=True)

    print_performance(performance, args)
    print_stage("REGRESSION FIDELITY: WRACE vs LIME")
    print(json.dumps(json_safe(regression), ensure_ascii=False, indent=2))
    print_stage("RANKING FIDELITY: METHODS vs LIME")
    print(json.dumps(json_safe(ranking), ensure_ascii=False, indent=2))
    print_efficiency(efficiency_report)

    valid_rate = efficiency_report.get("prompt_valid_index_rate")
    if valid_rate is not None and valid_rate < 0.5:
        print(f"\n[warning] prompt_valid_index_rate={valid_rate:.3f} is low: the Prompt baseline mostly "
              "fell back to the default word order. For Qwen3 check --enable_thinking false and "
              "--prompt_max_new_tokens.", flush=True)

    total_wall_time = time.perf_counter() - run_start_time
    print_stage("EVALUATION COMPLETED")
    print(f"Evaluated examples: {len(all_samples):,}/{selected_count:,}")
    print(f"Per-example results: {results_path}")
    print(f"Summary: {os.path.join(args.output_dir, 'summary.json')}")
    print(f"Performance CSV: {performance_csv}")
    print(f"Evaluation time (excluding model loading): {evaluation_elapsed / 60:.2f} min")
    print(f"Total wall time (including model loading): {total_wall_time / 60:.2f} min")


if __name__ == "__main__":
    main()