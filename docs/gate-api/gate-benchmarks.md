---
title: "Benchmarks"
product: gate
section: gate-api
order: 3
icon: BarChart3
description: "Reproducible 800-case zero-leakage CPU benchmarks for Weavetab Gate v2.0 vs Gate v1.1 and Google gemini-decision-1."
---

# Benchmarks

All numbers below were measured on a **Windows 4-core CPU (no GPU)** against Google's `gemini-decision-1` cloud API across **800 zero-leakage test cases** (`benchmarks/blind_v20/suite.jsonl`, SHA-256 frozen in `manifest.json`) spanning 8 suites: Agentic/Tool Routing, Safety/Prompt-Injection Yes/No, Hard Negation/Sarcasm, Developer Logs/Stack Traces, Ordered Rubric Scoring, Sentiment, Spam/Phishing/Intent, and Multimodal UI/Natural Vision (`16:9`, `9:19.5`, `1:1`).

## Head-to-Head Summary (`86.00 MB` Combined ONNX)

| Suite (100 Cases Each) | **Weavetab Gate v2.0** (Local CPU) | **Weavetab Gate v1.1** (Local CPU) | **Google `gemini-decision-1`** (Cloud API) |
|---|---|---|---|
| **Overall (800 cases)** | **`84.88%` (`679/800`)** (+34.1 pts vs v1.1) | `50.75%` (`406/800`) | `95.35%` (`758/795`, **5 blocked**) |
| **Multimodal UI Vision (100)** | **`100.0%`** (`100/100`) | `50.0%` | **`100.0%`** (`100/100`) |
| **Dev Logs & Stack Traces (100)** | **`94.0%`** | `61.0%` | `100.0%` |
| **Hard Negation & Sarcasm (100)** | **`89.0%`** | `70.0%` | `98.0%` |
| **Safety Yes/No (100)** | **`87.0%`** | `52.0%` | `100.0%` of 95 (**5 blocked**) |
| **Agentic & Tool Routing (100)** | **`84.0%`** | `51.0%` | `100.0%` |
| **Sentiment (100)** | **`80.0%`** | `53.0%` | `83.0%` |
| **Spam, Phishing & Intent (100)** | **`75.0%`** | `48.0%` | `100.0%` |
| **Ordered Rubric Score (100)** | **`70.0%`** (`MAE 0.354`) | `21.0%` (`MAE 1.169`) | `82.0%` (`MAE 0.164`) |
| **Calibration (`ECE-10` / `Brier`)** | **`0.0808` / `0.1134`** | `0.2464` / `0.3051` | `0.0470` / `0.0390` |
| **Latency (`ms/item`)** | **`122.56 ms/item`** (`4.5×` faster) | `286.01 ms/item` | `555.39 ms/item` |
| **Content-Policy Blocks** | **`0`** (100% local) | **`0`** (100% local) | **`5`** (`400 prohibited_content`) |
| **Cost & Shipped ONNX Footprint** | **`$0`** · `86.00 MB` (`61.34 MB` + `24.67 MB`) | **`$0`** · `99.95 MB` | `$0.10` per 1M input tokens |

## Visual Comparisons

![Chart 1: Zero-Shot Accuracy Across 8 Blind Suites](/images/gate/chart1_gate_accuracy.png?v=2.0)

![Chart 2: Per-Decision Latency & Calibration](/images/gate/chart2_gate_latency.png?v=2.0)

![Chart 3: Gate v2.0 Batch Scaling & Scorecard](/images/gate/chart3_gate_scaling.png?v=2.0)

## Reproducing Locally

```bash
# Single-item text + vision + 5-case routing eval
cargo run --release --example bench

# 10,000 unique items in one call
cargo run --release --example bench -- --batch

# Full 800-case blind comparison suite
python scripts/bench_compare.py --suite benchmarks/blind_v20/suite.jsonl --engines gate_v20,gate_v11,gemini
```
