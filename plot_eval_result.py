#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create publication-quality diagnostic plots from saved WRACE evaluation outputs.
No model loading or inference is performed.

Expected input files:
  per_example_results.jsonl
  summary.json
  regression_fidelity.json
  ranking_fidelity.json
  efficiency.json
  performance.csv

Example:
  python plot_wrace_results.py --input_dir /path/to/essential_evaluation
  python plot_wrace_results.py --input_dir /path/to/essential_evaluation --format png,pdf
"""

import argparse
import csv
import json
import os
import warnings
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from tqdm.auto import tqdm


METHODS = ("lime", "prompt", "random", "wrace")
METHOD_LABELS = {"lime": "LIME", "prompt": "Prompt", "random": "Random", "wrace": "WRACE"}
MODES = ("keep_top_k", "remove_top_k")
MODE_LABELS = {"keep_top_k": "Keep Top-K", "remove_top_k": "Remove Top-K"}
METRICS = ("bleurt", "exact_match", "token_f1")
METRIC_LABELS = {"bleurt": "BLEURT", "exact_match": "Exact Match", "token_f1": "Token F1"}


def load_json(path, required=True):
    if not os.path.isfile(path):
        if required:
            raise FileNotFoundError(f"Required file not found: {path}")
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required file not found: {path}")
    rows = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(tqdm(file, desc="Loading per-example JSONL", unit="line"), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    if not rows:
        raise RuntimeError(f"No records found in {path}")
    return rows


def as_float(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else np.nan
    except (TypeError, ValueError):
        return np.nan


def get_ci(stats):
    if not isinstance(stats, dict):
        return np.nan, np.nan
    return as_float(stats.get("ci_lower")), as_float(stats.get("ci_upper"))


def get_mean(stats):
    return as_float(stats.get("mean")) if isinstance(stats, dict) else np.nan


def save_figure(fig, output_dir, name, formats, dpi):
    for fmt in formats:
        path = os.path.join(output_dir, f"{name}.{fmt}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def finish_axis(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, fontsize=12, weight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def extract_k_values(summary, performance):
    values = summary.get("k_values")
    if values:
        return sorted(int(value) for value in values)
    found = set()
    for method in performance.get("methods", {}).values():
        for mode in method.values():
            found.update(int(k) for k in mode)
    if not found:
        raise RuntimeError("Could not determine K values from summary.json or performance.json.")
    return sorted(found)


def plot_performance_curves(performance, k_values, output_dir, formats, dpi):
    for mode in MODES:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
        for ax, metric in zip(axes, METRICS):
            for method in METHODS:
                means, lower, upper = [], [], []
                for k in k_values:
                    stats = performance["methods"][method][mode][str(k)][metric if metric == "bleurt" else ("exact_match" if metric == "exact_match" else "token_f1")]
                    means.append(get_mean(stats))
                    lo, hi = get_ci(stats)
                    lower.append(max(0.0, means[-1] - lo) if np.isfinite(lo) and np.isfinite(means[-1]) else np.nan)
                    upper.append(max(0.0, hi - means[-1]) if np.isfinite(hi) and np.isfinite(means[-1]) else np.nan)
                ax.errorbar(k_values, means, yerr=np.asarray([lower, upper]), marker="o", linewidth=2,
                            capsize=3, label=METHOD_LABELS[method])
            finish_axis(ax, f"{MODE_LABELS[mode]} — {METRIC_LABELS[metric]}", "K (number of selected words)", METRIC_LABELS[metric])
            ax.set_xticks(k_values)
            ax.legend(frameon=False)
        save_figure(fig, output_dir, f"01_{mode}_performance_curves", formats, dpi)


def plot_sufficiency_comprehensiveness(performance, k_values, output_dir, formats, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, metric, mode in ((axes[0], "sufficiency", "keep_top_k"), (axes[1], "comprehensiveness", "remove_top_k")):
        for method in METHODS:
            means, low, high = [], [], []
            for k in k_values:
                stats = performance["methods"][method][mode][str(k)].get(metric)
                means.append(get_mean(stats))
                lo, hi = get_ci(stats)
                low.append(max(0.0, means[-1] - lo) if np.isfinite(lo) and np.isfinite(means[-1]) else np.nan)
                high.append(max(0.0, hi - means[-1]) if np.isfinite(hi) and np.isfinite(means[-1]) else np.nan)
            ax.errorbar(k_values, means, yerr=np.asarray([low, high]), marker="o", linewidth=2,
                        capsize=3, label=METHOD_LABELS[method])
        title = "Sufficiency: BLEURT(full) − BLEURT(keep)" if metric == "sufficiency" else "Comprehensiveness: BLEURT(full) − BLEURT(remove)"
        finish_axis(ax, title, "K (number of selected words)", metric.capitalize())
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_xticks(k_values)
        ax.legend(frameon=False)
    save_figure(fig, output_dir, "02_sufficiency_comprehensiveness", formats, dpi)


def plot_paired_delta(performance, k_values, output_dir, formats, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, mode in zip(axes, MODES):
        for method in ("prompt", "random", "wrace"):
            means, low, high = [], [], []
            for k in k_values:
                stats = performance["methods"][method][mode][str(k)]["paired_bleurt_difference_vs_lime"]
                means.append(get_mean(stats))
                lo, hi = get_ci(stats)
                low.append(max(0.0, means[-1] - lo) if np.isfinite(lo) and np.isfinite(means[-1]) else np.nan)
                high.append(max(0.0, hi - means[-1]) if np.isfinite(hi) and np.isfinite(means[-1]) else np.nan)
            ax.errorbar(k_values, means, yerr=np.asarray([low, high]), marker="o", capsize=3,
                        linewidth=2, label=f"{METHOD_LABELS[method]} − LIME")
        ax.axhline(0, color="black", linewidth=1)
        finish_axis(ax, f"Paired BLEURT difference vs LIME — {MODE_LABELS[mode]}", "K", "Δ BLEURT (method − LIME)")
        ax.set_xticks(k_values)
        ax.legend(frameon=False)
    save_figure(fig, output_dir, "03_paired_bleurt_delta_vs_lime", formats, dpi)


def plot_ranking_fidelity(ranking, k_values, output_dir, formats, dpi):
    metrics = ("precision", "recall", "f1", "ndcg")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, metric in zip(axes.flat, metrics):
        for method in METHODS:
            means, low, high = [], [], []
            for k in k_values:
                stats = ranking[method][str(k)][metric]
                means.append(get_mean(stats))
                lo, hi = get_ci(stats)
                low.append(max(0.0, means[-1] - lo) if np.isfinite(lo) and np.isfinite(means[-1]) else np.nan)
                high.append(max(0.0, hi - means[-1]) if np.isfinite(hi) and np.isfinite(means[-1]) else np.nan)
            ax.errorbar(k_values, means, yerr=np.asarray([low, high]), marker="o", capsize=3,
                        linewidth=2, label=METHOD_LABELS[method])
        finish_axis(ax, f"{metric.upper()}@K", "K", metric.upper())
        ax.set_xticks(k_values)
        ax.set_ylim(-0.03, 1.03)
        ax.legend(frameon=False)
    save_figure(fig, output_dir, "04_ranking_fidelity", formats, dpi)


def plot_regression_summary(regression, examples, output_dir, formats, dpi, max_scatter=150000):
    macro = regression.get("macro_per_example", {})
    pooled = regression.get("pooled_words", {})
    metrics = ("mse", "rmse", "mae", "pearson", "spearman", "kendall", "r2")
    labels = [metric.upper() for metric in metrics]
    means = [get_mean(macro.get(metric)) for metric in metrics]
    lows, highs = [], []
    for metric, mean in zip(metrics, means):
        lo, hi = get_ci(macro.get(metric))
        lows.append(max(0.0, mean - lo) if np.isfinite(lo) and np.isfinite(mean) else np.nan)
        highs.append(max(0.0, hi - mean) if np.isfinite(hi) and np.isfinite(mean) else np.nan)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(metrics))
    ax.errorbar(x, means, yerr=np.asarray([lows, highs]), fmt="o", capsize=4, markersize=7, linewidth=1.8)
    ax.set_xticks(x, labels)
    finish_axis(ax, "WRACE regression fidelity — macro per-example mean and 95% CI", "Metric", "Value")
    save_figure(fig, output_dir, "05_regression_macro_metrics", formats, dpi)

    targets, predictions = [], []
    rng = np.random.default_rng(42)
    total = sum(len(row.get("lime_scores", [])) for row in examples)
    remaining = max_scatter
    for row in tqdm(examples, desc="Preparing word-level scatter", unit="example"):
        y = np.asarray(row.get("lime_scores", []), dtype=np.float32)
        p = np.asarray(row.get("wrace_scores", []), dtype=np.float32)
        n = min(len(y), len(p))
        if n == 0:
            continue
        if n > remaining:
            indices = rng.choice(n, size=max(0, remaining), replace=False)
            y, p = y[indices], p[indices]
        else:
            y, p = y[:n], p[:n]
        if len(y):
            targets.append(y)
            predictions.append(p)
            remaining -= len(y)
        if remaining <= 0:
            break
    if targets:
        y = np.concatenate(targets)
        p = np.concatenate(predictions)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        hb = ax.hexbin(y, p, gridsize=65, mincnt=1, bins="log")
        low = float(min(np.min(y), np.min(p)))
        high = float(max(np.max(y), np.max(p)))
        ax.plot([low, high], [low, high], linestyle="--", linewidth=1.5, label="y = x")
        finish_axis(ax, f"Word-level WRACE vs LIME coefficients (hexbin; n={len(y):,})", "LIME coefficient", "WRACE predicted coefficient")
        fig.colorbar(hb, ax=ax, label="log10(count)")
        ax.legend(frameon=False)
        save_figure(fig, output_dir, "06_word_level_lime_vs_wrace_hexbin", formats, dpi)

    per_example = defaultdict(list)
    for row in examples:
        for metric in metrics:
            value = as_float(row.get("regression_metrics", {}).get(metric))
            if np.isfinite(value):
                per_example[metric].append(value)
    selected = ("pearson", "spearman", "kendall", "r2")
    data = [per_example[m] for m in selected if per_example[m]]
    labels = [m.upper() for m in selected if per_example[m]]
    if data:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=False)  
        finish_axis(ax, "Distribution of per-example regression metrics", "Metric", "Per-example value")
        save_figure(fig, output_dir, "07_per_example_regression_distributions", formats, dpi)

    pooled_metrics = {key: as_float(value) for key, value in pooled.items() if key != "words"}
    with open(os.path.join(output_dir, "regression_metrics_table.csv"), "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "macro_mean", "macro_ci_lower", "macro_ci_upper", "pooled_words"])
        for metric in metrics:
            stats = macro.get(metric, {})
            lo, hi = get_ci(stats)
            writer.writerow([metric, get_mean(stats), lo, hi, pooled_metrics.get(metric)])


def plot_example_distributions(examples, k_values, output_dir, formats, dpi):
    # Distribution of sample-level BLEURT scores for the largest K.
    k = str(max(k_values))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for ax, mode in zip(axes, MODES):
        data, labels = [], []
        for method in METHODS:
            values = [as_float(row.get("scores", {}).get(method, {}).get(mode, {}).get(k, {}).get("bleurt")) for row in examples]
            values = [value for value in values if np.isfinite(value)]
            if values:
                data.append(values)
                labels.append(METHOD_LABELS[method])
        if data:
            ax.boxplot(data, tick_labels=labels, showfliers=False)
        finish_axis(ax, f"Per-example BLEURT distribution — {MODE_LABELS[mode]} K={k}", "Method", "BLEURT")
    save_figure(fig, output_dir, "08_per_example_bleurt_distributions", formats, dpi)

    # Per-example baseline and metric variability.
    baseline = [as_float(row.get("baseline", {}).get("bleurt_self")) for row in examples]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist([x for x in baseline if np.isfinite(x)], bins=30, edgecolor="black", alpha=0.8)
    finish_axis(ax, "Distribution of full-context self-BLEURT", "BLEURT", "Number of examples")
    save_figure(fig, output_dir, "09_baseline_bleurt_distribution", formats, dpi)


def plot_efficiency(efficiency, examples, output_dir, formats, dpi):
    keys = {
        "LIME explanation": efficiency.get("lime_explanation_time_sec", {}).get("mean"),
        "WRACE head inference": efficiency.get("wrace_inference_only_sec_per_example"),
        "Prompt ranking": efficiency.get("prompt_ranking_sec_per_example"),
        "Random ranking": efficiency.get("random_ranking_sec_per_example"),
    }
    valid = [(key, as_float(value)) for key, value in keys.items() if np.isfinite(as_float(value))]
    if valid:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        labels, values = zip(*valid)
        bars = ax.bar(labels, values)
        ax.bar_label(bars, fmt="%.4g", padding=3)
        finish_axis(ax, "Mean explanation/ranking time per example", "Method / stage", "Seconds per example")
        ax.tick_params(axis="x", rotation=12)
        save_figure(fig, output_dir, "10_efficiency_per_example", formats, dpi)

    components = {
        "WRACE head": efficiency.get("wrace_inference_total_seconds"),
        "Prompt ranking": efficiency.get("prompt_ranking_total_seconds"),
        "Random ranking": efficiency.get("random_ranking_total_seconds"),
        "Candidate generation": efficiency.get("candidate_generation_seconds"),
        "Candidate BLEURT": efficiency.get("candidate_bleurt_seconds"),
        "Baseline BLEURT": efficiency.get("baseline_bleurt_seconds"),
    }
    valid = [(key, as_float(value)) for key, value in components.items() if np.isfinite(as_float(value))]
    if valid:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        labels, values = zip(*valid)
        bars = ax.bar(labels, values)
        ax.bar_label(bars, fmt="%.1f", padding=3)
        finish_axis(ax, "Total time by evaluation component", "Component", "Total seconds")
        ax.tick_params(axis="x", rotation=15)
        save_figure(fig, output_dir, "11_efficiency_component_times", formats, dpi)

    memory = {
        "Model load allocated": efficiency.get("gpu_model_load_allocated_gb"),
        "Model load reserved": efficiency.get("gpu_model_load_reserved_gb"),
        "Peak allocated": efficiency.get("gpu_peak_allocated_gb"),
        "Peak reserved": efficiency.get("gpu_peak_reserved_gb"),
    }
    valid = [(key, as_float(value)) for key, value in memory.items() if np.isfinite(as_float(value))]
    if valid:
        fig, ax = plt.subplots(figsize=(8, 5))
        labels, values = zip(*valid)
        bars = ax.bar(labels, values)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        finish_axis(ax, "GPU memory usage", "Measurement", "GB")
        ax.tick_params(axis="x", rotation=10)
        save_figure(fig, output_dir, "12_gpu_memory", formats, dpi)

    rate = as_float(efficiency.get("prompt_valid_index_rate"))
    if np.isfinite(rate):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.bar(["Valid Prompt indices", "Invalid / missing"], [rate * 100, (1 - rate) * 100])
        ax.set_ylim(0, 100)
        finish_axis(ax, "Prompt ranking output validity", "Index status", "Percentage (%)")
        save_figure(fig, output_dir, "13_prompt_index_validity", formats, dpi)


def plot_context_length_analysis(examples, k_values, output_dir, formats, dpi):
    lengths, wrace_corr, prompt_corr = [], [], []
    for row in examples:
        n = len(row.get("lime_scores", []))
        if n <= 0:
            continue
        lengths.append(n)
        wrace_corr.append(as_float(row.get("regression_metrics", {}).get("spearman")))
        prompt_corr.append(as_float(row.get("ranking_metrics", {}).get("prompt", {}).get(str(max(k_values)), {}).get("ndcg")))
    lengths = np.asarray(lengths, dtype=float)
    wrace_corr = np.asarray(wrace_corr, dtype=float)
    prompt_corr = np.asarray(prompt_corr, dtype=float)
    if len(lengths) < 3:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, values, label in ((axes[0], wrace_corr, "WRACE per-example Spearman"),
                              (axes[1], prompt_corr, f"Prompt NDCG@{max(k_values)}")):
        valid = np.isfinite(values)
        ax.scatter(lengths[valid], values[valid], alpha=0.45, s=18)
        if np.sum(valid) >= 3 and np.std(lengths[valid]) > 0:
            slope, intercept = np.polyfit(lengths[valid], values[valid], 1)
            x = np.linspace(np.min(lengths[valid]), np.max(lengths[valid]), 100)
            ax.plot(x, slope * x + intercept, linestyle="--", linewidth=2)
        finish_axis(ax, f"Performance vs context length — {label}", "Number of context words", label)
    save_figure(fig, output_dir, "14_performance_vs_context_length", formats, dpi)


def write_plot_index(output_dir, files):
    path = os.path.join(output_dir, "PLOT_INDEX.txt")
    with open(path, "w", encoding="utf-8") as file:
        file.write("WRACE evaluation plots\n")
        file.write("======================\n\n")
        for name, description in files:
            file.write(f"{name}: {description}\n")
        file.write("\nNote: plots are generated only from saved evaluation outputs; no inference is run.\n")


def main():
    parser = argparse.ArgumentParser(description="Plot saved WRACE evaluation results without rerunning models.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing saved evaluation outputs.")
    parser.add_argument("--output_dir", type=str, default=None, help="Plot directory; default: INPUT_DIR/plots.")
    parser.add_argument("--format", type=str, default="png,pdf", help="Comma-separated output formats: png,pdf,svg.")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--max_scatter_words", type=int, default=150000)
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir or os.path.join(input_dir, "plots"))
    os.makedirs(output_dir, exist_ok=True)
    formats = [value.strip().lower() for value in args.format.split(",") if value.strip()]
    allowed = {"png", "pdf", "svg"}
    if not formats or any(value not in allowed for value in formats):
        parser.error("--format must contain one or more of png,pdf,svg.")

    print(f"[input]  {input_dir}", flush=True)
    print(f"[output] {output_dir}", flush=True)
    examples = load_jsonl(os.path.join(input_dir, "per_example_results.jsonl"))
    summary = load_json(os.path.join(input_dir, "summary.json"))
    regression = load_json(os.path.join(input_dir, "regression_fidelity.json"), required=False)
    ranking = load_json(os.path.join(input_dir, "ranking_fidelity.json"), required=False)
    efficiency = load_json(os.path.join(input_dir, "efficiency.json"), required=False)
    if regression is None:
        regression = summary.get("regression_fidelity", {})
    if ranking is None:
        ranking = summary.get("ranking_fidelity", {})
    if efficiency is None:
        efficiency = summary.get("efficiency", {})
    performance = summary.get("performance")
    if not performance:
        raise KeyError("summary.json does not contain 'performance'.")
    k_values = extract_k_values(summary, performance)
    print(f"[data] examples={len(examples):,} | K={k_values} | formats={formats}", flush=True)

    plots = [
        ("01_keep_top_k_performance_curves", "BLEURT, EM and Token F1 with cluster-bootstrap 95% CI."),
        ("01_remove_top_k_performance_curves", "BLEURT, EM and Token F1 with cluster-bootstrap 95% CI."),
        ("02_sufficiency_comprehensiveness", "Sufficiency and comprehensiveness across K."),
        ("03_paired_bleurt_delta_vs_lime", "Paired BLEURT difference from LIME with 95% CI."),
        ("04_ranking_fidelity", "Precision@K, Recall@K, F1@K and NDCG@K."),
        ("05_regression_macro_metrics", "Macro per-example regression metrics and 95% CI."),
        ("06_word_level_lime_vs_wrace_hexbin", "Word-level LIME versus WRACE coefficient agreement."),
        ("07_per_example_regression_distributions", "Per-example correlation and R2 distributions."),
        ("08_per_example_bleurt_distributions", "Per-example Keep/Remove BLEURT distributions."),
        ("09_baseline_bleurt_distribution", "Distribution of full-context self-BLEURT."),
        ("10_efficiency_per_example", "Mean per-example method/stage timings."),
        ("11_efficiency_component_times", "Total runtime by evaluation component."),
        ("12_gpu_memory", "GPU allocated/reserved memory measurements."),
        ("13_prompt_index_validity", "Valid versus invalid Prompt-selected indices."),
        ("14_performance_vs_context_length", "Relationship between context length and WRACE/Prompt performance."),
    ]

    jobs = [
        ("Performance curves", lambda: plot_performance_curves(performance, k_values, output_dir, formats, args.dpi)),
        ("Sufficiency / comprehensiveness", lambda: plot_sufficiency_comprehensiveness(performance, k_values, output_dir, formats, args.dpi)),
        ("Paired delta vs LIME", lambda: plot_paired_delta(performance, k_values, output_dir, formats, args.dpi)),
    ]
    if ranking:
        jobs.append(("Ranking fidelity", lambda: plot_ranking_fidelity(ranking, k_values, output_dir, formats, args.dpi)))
    if regression:
        jobs.append(("Regression fidelity", lambda: plot_regression_summary(regression, examples, output_dir, formats, args.dpi, args.max_scatter_words)))
    jobs.extend([
        ("Per-example distributions", lambda: plot_example_distributions(examples, k_values, output_dir, formats, args.dpi)),
        ("Efficiency", lambda: plot_efficiency(efficiency, examples, output_dir, formats, args.dpi)),
        ("Context length analysis", lambda: plot_context_length_analysis(examples, k_values, output_dir, formats, args.dpi)),
    ])
    for description, job in tqdm(jobs, desc="Generating plot groups", unit="group"):
        print(f"\n[plot] {description}", flush=True)
        job()

    write_plot_index(output_dir, plots)
    print(f"\n[done] Plot directory: {output_dir}", flush=True)
    print(f"[done] Input examples: {len(examples):,}", flush=True)
    print(f"[done] Output formats: {', '.join(formats)}", flush=True)


if __name__ == "__main__":
    main()
