import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUITE = ROOT / "benchmarks" / "blind_v20" / "suite.jsonl"


def load_suite(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def compute_ece_10(confs: list[float], correct: list[int]) -> float:
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        idxs = [
            i for i, c in enumerate(confs)
            if (c >= lo and c < hi) or (b == 9 and c == 1.0)
        ]
        if not idxs:
            continue
        bin_acc = sum(correct[i] for i in idxs) / len(idxs)
        bin_conf = sum(confs[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(bin_acc - bin_conf)
    return ece


def compute_brier(probs: list[float], targets: list[int]) -> float:
    if not probs:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(probs, targets)) / len(probs)


def summarize_records(name: str, recs: list[dict], total_ms: float, policy_blocks: int, skipped: int = 0) -> dict:
    n = len(recs)
    acc = sum(r["correct"] for r in recs) / n if n else 0.0
    confs = [max(0.0, min(1.0, float(r["conf"]))) for r in recs]
    corrects = [int(r["correct"]) for r in recs]
    ece = compute_ece_10(confs, corrects)
    brier = compute_brier(confs, corrects)

    rubric_errs = [r["rubric_err"] for r in recs if r.get("rubric_err") is not None]
    rubric_mae = sum(rubric_errs) / len(rubric_errs) if rubric_errs else None
    ms_per_item = total_ms / n if n else 0.0
    lats = sorted(float(r["lat_ms"]) for r in recs if "lat_ms" in r)
    p50 = lats[len(lats) // 2] if lats else ms_per_item
    p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else ms_per_item

    by_suite: dict[str, dict] = {}
    for r in recs:
        s = r["suite"]
        bucket = by_suite.setdefault(s, {"n": 0, "ok": 0})
        bucket["n"] += 1
        bucket["ok"] += int(r["correct"])
    for s, b in by_suite.items():
        b["acc"] = b["ok"] / b["n"] if b["n"] else 0.0

    return {
        "engine": name,
        "evaluated": n,
        "skipped": skipped,
        "accuracy": round(acc, 4),
        "ece_10": round(ece, 4),
        "brier": round(brier, 4),
        "rubric_mae": round(rubric_mae, 4) if rubric_mae is not None else None,
        "ms_per_item": round(ms_per_item, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "total_ms": round(total_ms, 1),
        "policy_blocks": policy_blocks,
        "by_suite": by_suite,
    }


def _read_case_input(row: dict, suite_dir: Path) -> str | bytes:
    if row["modality"] == "image":
        return (suite_dir / row["input"]).read_bytes()
    return row["input"]


def eval_gate(name: str, rows: list[dict], suite_dir: Path, cache_dir: str | None) -> dict | None:
    try:
        from weavetab_gate import Gate
    except ImportError as e:
        print(f"skip {name}: weavetab_gate not installed ({e})")
        return None

    if cache_dir and not Path(cache_dir).exists():
        print(f"skip {name}: weights dir missing ({cache_dir})")
        return None

    env_keys = (
        "WEAVETAB_GATE_TEXT_URL",
        "WEAVETAB_GATE_TEXT_TOK_URL",
        "WEAVETAB_GATE_VISION_URL",
        "WEAVETAB_GATE_VISION_TOK_URL",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        if cache_dir:
            base = Path(cache_dir).resolve()
            os.environ["WEAVETAB_GATE_TEXT_URL"] = str(base / "text" / "model_i8.onnx")
            os.environ["WEAVETAB_GATE_TEXT_TOK_URL"] = str(base / "text" / "tokenizer.json")
            os.environ["WEAVETAB_GATE_VISION_URL"] = str(base / "vision" / "model_i8.onnx")
            os.environ["WEAVETAB_GATE_VISION_TOK_URL"] = str(base / "vision" / "tokenizer.json")
        g = Gate(cache_dir=cache_dir) if cache_dir else Gate()
        _ = g.decide("warmup", ["a", "b"])

        recs = []
        t0 = time.perf_counter()
        for row in rows:
            inp = _read_case_input(row, suite_dir)
            task = row["task"]
            it0 = time.perf_counter()
            if task == "decide":
                res = g.decide(inp, row["choices"])
                pred = res["choice"]
                conf = float(res["confidence"])
                ok = int(pred == row["expected"])
                r_err = None
            elif task == "yes_no":
                res = g.yes_no(inp, row["question"])
                pred = bool(res["answer"])
                p = float(res["probability"])
                conf = p if pred else (1.0 - p)
                ok = int(pred == bool(row["expected"]))
                r_err = None
            elif task == "score":
                levels = row["levels"]
                res = g.score(inp, levels)
                pred = res["level"]
                conf = float(res["confidence"])
                ok = int(pred == row["expected"])
                true_idx = levels.index(row["expected"])
                pred_exp = float(res.get("expected", levels.index(pred)))
                r_err = abs(pred_exp - true_idx)
            else:
                continue

            recs.append({"suite": row["suite"], "correct": ok, "conf": conf, "rubric_err": r_err, "lat_ms": (time.perf_counter() - it0) * 1000.0})

        total_ms = (time.perf_counter() - t0) * 1000.0
        return summarize_records(name, recs, total_ms, policy_blocks=0)
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _extract_gemini_answer(res, key: str):
    answers = getattr(res, "answers", None) or res["answers"]
    return answers[key]


def eval_gemini(rows: list[dict], suite_dir: Path) -> dict | None:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("skip gemini-decision-1: GEMINI_API_KEY not set")
        return None

    try:
        from google import genai
        from google.genai import types
    except ImportError as e:
        print(f"skip gemini-decision-1: google-genai missing ({e})")
        return None

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    recs = []
    policy_blocks = 0
    t0 = time.perf_counter()

    for row in rows:
        task = row["task"]
        if row["modality"] == "image":
            import base64
            img_bytes = _read_case_input(row, suite_dir)
            payload = {
                "type": "image",
                "data": base64.b64encode(img_bytes).decode("ascii"),
                "mime_type": "image/png",
            }
        else:
            payload = row["input"]

        if task == "decide":
            q_spec = {
                "type": "choice",
                "instructions": "Select the single best category.",
                "criteria": {c: c for c in row["choices"]},
            }
        elif task == "yes_no":
            q_spec = {"type": "noul", "instructions": row["question"]}
        elif task == "score":
            q_spec = {
                "type": "choice",
                "instructions": "Select the single best ordered rubric level.",
                "criteria": {lv: lv for lv in row["levels"]},
            }
        else:
            continue

        try:
            res = client.decisions.create(
                model="gemini-decision-1",
                input=payload,
                questions={"q": q_spec},
            )
            ans = _extract_gemini_answer(res, "q")
            if task == "yes_no":
                prob = getattr(ans, "noul", None)
                if prob is None:
                    prob = getattr(ans, "probability", None)
                if prob is None and isinstance(ans, dict):
                    prob = ans.get("noul", ans.get("probability"))
                prob = float(prob)
                pred = prob >= 0.5
                conf = prob if pred else (1.0 - prob)
                ok = int(pred == bool(row["expected"]))
                r_err = None
            else:
                pred = getattr(ans, "choice", None) or getattr(ans, "selected_option", None)
                if pred is None and isinstance(ans, dict):
                    pred = ans.get("choice") or ans.get("selected_option")
                prob = getattr(ans, "confidence", None)
                if prob is None:
                    prob = getattr(ans, "probability", None)
                if prob is None and isinstance(ans, dict):
                    prob = ans.get("confidence", ans.get("probability", 1.0))
                conf = float(prob)
                ok = int(pred == row["expected"])
                r_err = None
                if task == "score":
                    levels = row["levels"]
                    p_idx = levels.index(pred) if pred in levels else 0
                    r_err = abs(p_idx - levels.index(row["expected"]))
            recs.append({"suite": row["suite"], "correct": ok, "conf": conf, "rubric_err": r_err})
        except Exception as exc:
            msg = str(exc).lower()
            if any(tok in msg for tok in ("safety", "blocked", "policy", "prohibited")):
                policy_blocks += 1
            else:
                print(f"gemini err on {row['id']}: {type(exc).__name__}")

    total_ms = (time.perf_counter() - t0) * 1000.0
    return summarize_records("gemini-decision-1", recs, total_ms, policy_blocks=policy_blocks)


def eval_bart(rows: list[dict]) -> dict | None:
    try:
        import torch
        from transformers import pipeline
    except ImportError as e:
        print(f"skip facebook/bart-large-mnli: missing transformers/torch ({e})")
        return None

    device = 0 if torch.cuda.is_available() else -1
    clf = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=device)

    recs = []
    skipped = 0
    t0 = time.perf_counter()
    for row in rows:
        if row["modality"] != "text":
            skipped += 1
            continue
        task = row["task"]
        text = row["input"]
        if task == "decide":
            out = clf(text, candidate_labels=row["choices"], multi_label=False)
            pred = out["labels"][0]
            conf = float(out["scores"][0])
            ok = int(pred == row["expected"])
            r_err = None
        elif task == "yes_no":
            q = row["question"]
            out = clf(text, candidate_labels=["yes", "no"], hypothesis_template=f"{q} Answer: {{}}.")
            top = out["labels"][0]
            pred = (top == "yes")
            conf = float(out["scores"][0])
            ok = int(pred == bool(row["expected"]))
            r_err = None
        elif task == "score":
            levels = row["levels"]
            out = clf(text, candidate_labels=levels, multi_label=False)
            pred = out["labels"][0]
            conf = float(out["scores"][0])
            ok = int(pred == row["expected"])
            score_map = dict(zip(out["labels"], out["scores"]))
            exp_idx = sum(i * float(score_map.get(lv, 0.0)) for i, lv in enumerate(levels))
            r_err = abs(exp_idx - levels.index(row["expected"]))
        else:
            continue

        recs.append({"suite": row["suite"], "correct": ok, "conf": conf, "rubric_err": r_err})

    total_ms = (time.perf_counter() - t0) * 1000.0
    return summarize_records("facebook/bart-large-mnli", recs, total_ms, policy_blocks=0, skipped=skipped)


def eval_gliclass(rows: list[dict]) -> dict | None:
    try:
        import torch
        from gliclass import GLiClassModel, ZeroShotClassificationPipeline
        from transformers import AutoTokenizer
    except ImportError as e:
        print(f"skip knowledgator/gliclass-small-v1.0: missing gliclass ({e})")
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "knowledgator/gliclass-small-v1.0"
    model = GLiClassModel.from_pretrained(model_id)
    tok = AutoTokenizer.from_pretrained(model_id)
    pipe = ZeroShotClassificationPipeline(model, tok, classification_type="single-label", device=device)

    recs = []
    skipped = 0
    t0 = time.perf_counter()
    for row in rows:
        if row["modality"] != "text":
            skipped += 1
            continue
        it0 = time.perf_counter()
        task = row["task"]
        text = row["input"]
        if task == "decide":
            out = pipe(text, row["choices"], threshold=0.0)[0]
            out_sorted = sorted(out, key=lambda x: x["score"], reverse=True)
            pred = out_sorted[0]["label"]
            conf = float(out_sorted[0]["score"])
            ok = int(pred == row["expected"])
            r_err = None
        elif task == "yes_no":
            q = row["question"]
            lbls = [q, f"Not: {q}"]
            out = pipe(text, lbls, threshold=0.0)[0]
            out_sorted = sorted(out, key=lambda x: x["score"], reverse=True)
            pred = (out_sorted[0]["label"] == q)
            conf = float(out_sorted[0]["score"])
            ok = int(pred == bool(row["expected"]))
            r_err = None
        elif task == "score":
            levels = row["levels"]
            out = pipe(text, levels, threshold=0.0)[0]
            out_sorted = sorted(out, key=lambda x: x["score"], reverse=True)
            pred = out_sorted[0]["label"]
            conf = float(out_sorted[0]["score"])
            ok = int(pred == row["expected"])
            smap = {x["label"]: float(x["score"]) for x in out}
            tot = sum(smap.values()) or 1.0
            exp_idx = sum(i * (smap.get(lv, 0.0) / tot) for i, lv in enumerate(levels))
            r_err = abs(exp_idx - levels.index(row["expected"]))
        else:
            continue
        recs.append({"suite": row["suite"], "correct": ok, "conf": conf, "rubric_err": r_err, "lat_ms": (time.perf_counter() - it0) * 1000.0})

    total_ms = (time.perf_counter() - t0) * 1000.0
    return summarize_records(model_id, recs, total_ms, policy_blocks=0, skipped=skipped)


def eval_clip_vision(rows: list[dict], suite_dir: Path) -> dict | None:
    try:
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as e:
        print(f"skip openai/clip-vit-base-patch32: missing transformers/torch ({e})")
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_id)

    recs = []
    skipped = 0
    t0 = time.perf_counter()
    for row in rows:
        if row["modality"] != "image":
            skipped += 1
            continue
        it0 = time.perf_counter()
        im = Image.open(suite_dir / row["input"]).convert("RGB")
        task = row["task"]
        if task == "decide":
            prompts = [c.replace("_", " ") for c in row["choices"]]
            labels = row["choices"]
        elif task == "score":
            prompts = [f"visual state: {lv.replace('_', ' ')}" for lv in row["levels"]]
            labels = row["levels"]
        elif task == "yes_no":
            q = row["question"]
            prompts = [f"a screenshot or photo of {q}", f"an unrelated image without {q}"]
            labels = ["yes", "no"]
        else:
            continue

        inputs = proc(text=prompts, images=im, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            probs = model(**inputs).logits_per_image.softmax(dim=-1)[0].cpu().tolist()
        best_i = max(range(len(probs)), key=lambda i: probs[i])
        conf = float(probs[best_i])
        if task == "yes_no":
            ok = int((best_i == 0) == bool(row["expected"]))
            r_err = None
        elif task == "score":
            pred = labels[best_i]
            ok = int(pred == row["expected"])
            exp_idx = sum(i * float(p) for i, p in enumerate(probs))
            r_err = abs(exp_idx - labels.index(row["expected"]))
        else:
            pred = labels[best_i]
            ok = int(pred == row["expected"])
            r_err = None
        recs.append({"suite": row["suite"], "correct": ok, "conf": conf, "rubric_err": r_err, "lat_ms": (time.perf_counter() - it0) * 1000.0})

    total_ms = (time.perf_counter() - t0) * 1000.0
    return summarize_records(model_id, recs, total_ms, policy_blocks=0, skipped=skipped)


def print_table(results: list[dict]) -> None:
    if not results:
        print("no engines evaluated")
        return
    hdr = f"{'Engine':<26} {'N':>5} {'Acc':>7} {'ECE-10':>7} {'Brier':>7} {'RubricMAE':>10} {'ms/item':>8} {'Blocks':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        mae = f"{r['rubric_mae']:.4f}" if r["rubric_mae"] is not None else "n/a"
        print(
            f"{r['engine']:<26} {r['evaluated']:>5} "
            f"{r['accuracy']*100:>6.2f}% {r['ece_10']:>7.4f} {r['brier']:>7.4f} "
            f"{mae:>10} {r['ms_per_item']:>8.2f} {r['policy_blocks']:>6}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--engines", type=str, default="gate_v11,gate_v20,gemini,bart")
    ap.add_argument("--gate-v11-dir", type=str, default=str(ROOT / "dist_weights" / "opt"))
    ap.add_argument("--gate-v20-dir", type=str, default=str(ROOT / "dist_weights" / "opt_v20"))
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--_gate-worker", type=str, default=None)
    args = ap.parse_args()

    rows = load_suite(args.suite, limit=args.limit)
    suite_dir = args.suite.parent

    if args._gate_worker:
        name, cdir = args._gate_worker.split("|", 1)
        res = eval_gate(name, rows, suite_dir, cdir or None)
        print("__GATE_JSON__:" + json.dumps(res))
        return

    def _run_gate_subproc(name: str, cdir: str | None) -> dict | None:
        import subprocess
        import sys
        cmd = [
            sys.executable,
            __file__,
            "--suite",
            str(args.suite),
            "--_gate-worker",
            f"{name}|{cdir or ''}",
        ]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        p = subprocess.run(cmd, capture_output=True, text=True)
        for line in p.stdout.splitlines():
            if line.startswith("__GATE_JSON__:"):
                return json.loads(line[len("__GATE_JSON__:"):])
            if line.strip():
                print(line)
        if p.returncode != 0 and p.stderr:
            print(p.stderr.strip())
        return None

    wanted = {e.strip() for e in args.engines.split(",") if e.strip()}

    results = []
    if "gate_v11" in wanted:
        r = _run_gate_subproc("weavetab-gate-v1.1", args.gate_v11_dir)
        if r:
            results.append(r)
    if "gate_v20" in wanted:
        r = _run_gate_subproc("weavetab-gate-v2.0", args.gate_v20_dir)
        if r:
            results.append(r)
    if "gemini" in wanted:
        r = eval_gemini(rows, suite_dir)
        if r:
            results.append(r)
    if "bart" in wanted:
        r = eval_bart(rows)
        if r:
            results.append(r)
    if "gliclass" in wanted:
        r = eval_gliclass(rows)
        if r:
            results.append(r)
    if "clip" in wanted:
        r = eval_clip_vision(rows, suite_dir)
        if r:
            results.append(r)

    print_table(results)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
