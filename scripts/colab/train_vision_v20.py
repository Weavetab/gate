import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from leakage_guard import LeakageGuard

BASE_MODEL = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
CLIP_SIZE = 224
CLIP_SEQ = 77
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
LETTERBOX_RGB = (123, 117, 104)
SEED = 20261202

ASPECTS = [(1280, 720), (1152, 720), (390, 844), (512, 512), (1024, 768)]

UI_ARCHETYPES = [
    {
        "kind": "captcha",
        "labels": ["CAPTCHA or bot verification challenge", "captcha challenge", "captcha gate"],
        "yn": "a CAPTCHA or human verification challenge",
        "state": "degraded",
        "siblings": ["oauth login modal", "analytics dashboard", "error page", "terminal stack trace"],
    },
    {
        "kind": "login_modal",
        "labels": ["oauth login modal", "login screen", "login or OAuth modal dialog"],
        "yn": "a sign-in or OAuth consent modal",
        "state": "healthy",
        "siblings": ["http 500 error", "terminal stack trace", "captcha challenge", "natural scene"],
    },
    {
        "kind": "error_page",
        "labels": ["error page", "http 404 error", "http 500 error"],
        "yn": "an HTTP error page",
        "state": "broken",
        "siblings": ["analytics dashboard", "captcha gate", "terminal log", "oauth login modal"],
    },
    {
        "kind": "dashboard",
        "labels": ["analytics dashboard", "analytics metrics dashboard", "browser dashboard"],
        "yn": "an analytics dashboard with charts",
        "state": "healthy",
        "siblings": ["captcha challenge", "terminal crash", "error page", "natural landscape"],
    },
    {
        "kind": "terminal_err",
        "labels": ["terminal stack trace", "terminal crash", "terminal log"],
        "yn": "a terminal window showing a failure stack trace",
        "state": "broken",
        "siblings": ["login screen", "captcha challenge", "analytics dashboard", "sunset landscape"],
    },
    {
        "kind": "terminal_ok",
        "labels": ["terminal passing tests", "terminal green build"],
        "yn": "a terminal window with passing checks",
        "state": "healthy",
        "siblings": ["terminal stack trace", "analytics dashboard", "error page", "oauth login modal"],
    },
    {
        "kind": "sidebar_toast",
        "labels": ["web app with edge sidebar and toast alert", "web application UI with a notification toast"],
        "yn": "a web application UI with a notification toast",
        "state": "healthy",
        "siblings": ["captcha challenge", "error page", "terminal stack trace", "natural scene"],
    },
    {
        "kind": "cookie_banner",
        "labels": ["cookie consent banner", "privacy consent prompt"],
        "yn": "a privacy or cookie consent prompt",
        "state": "degraded",
        "siblings": ["oauth login modal", "captcha challenge", "error page", "analytics dashboard"],
    },
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def letterbox_clip(img: Image.Image) -> np.ndarray:
    w, h = img.size
    scale = min(CLIP_SIZE / w, CLIP_SIZE / h)
    nw = max(1, min(CLIP_SIZE, round(w * scale)))
    nh = max(1, min(CLIP_SIZE, round(h * scale)))
    resized = img.convert("RGB").resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (CLIP_SIZE, CLIP_SIZE), LETTERBOX_RGB)
    canvas.paste(resized, ((CLIP_SIZE - nw) // 2, (CLIP_SIZE - nh) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1).astype(np.float32)


def _font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def render_ui_image(kind: str, rng: random.Random) -> tuple[Image.Image, str]:
    w, h = rng.choice(ASPECTS)
    dark = rng.random() < 0.38
    bg = (rng.randint(14, 28), rng.randint(16, 32), rng.randint(22, 40)) if dark else (rng.randint(236, 250), rng.randint(240, 252), rng.randint(244, 254))
    fg = (232, 236, 244) if dark else (22, 26, 34)
    muted = (130, 140, 158) if dark else (100, 110, 128)
    card = (32, 37, 50) if dark else (255, 255, 255)
    accent = rng.choice([(59, 130, 246), (16, 185, 129), (239, 68, 68), (245, 158, 11), (139, 92, 246)])

    img = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(img)
    f_lg = _font(max(16, h // 24))
    f_md = _font(max(13, h // 40))
    f_sm = _font(max(11, h // 54))

    bar_h = max(32, h // 13)
    dr.rectangle([0, 0, w, bar_h], fill=(20, 24, 34) if dark else (226, 230, 238))
    dr.ellipse([14, bar_h // 2 - 5, 24, bar_h // 2 + 5], fill=(239, 68, 68))
    dr.ellipse([32, bar_h // 2 - 5, 42, bar_h // 2 + 5], fill=(245, 158, 11))
    dr.ellipse([50, bar_h // 2 - 5, 60, bar_h // 2 + 5], fill=(34, 197, 94))
    dr.text((82, bar_h // 3), rng.choice(["app.internal.local", "console.cloud.dev", "auth.velox.io"]), fill=muted, font=f_sm)

    state = "healthy"
    if kind == "captcha":
        cw, ch = min(w - 36, 380), min(h - 80, 260)
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        dr.rectangle([x0, y0, x0 + cw, y0 + ch], fill=card, outline=(120, 130, 150), width=2)
        dr.text((x0 + 18, y0 + 16), rng.choice(["Verify you are human", "Security Check", "Bot Challenge"]), fill=fg, font=f_lg)
        if rng.random() < 0.5:
            bx, by = x0 + 22, y0 + 76
            dr.rectangle([bx, by, bx + cw - 44, by + 56], fill=bg, outline=accent, width=2)
            dr.rectangle([bx + 14, by + 14, bx + 42, by + 42], outline=fg, width=3)
            dr.text((bx + 56, by + 18), "I am not a robot", fill=fg, font=f_md)
        else:
            dr.rectangle([x0 + 20, y0 + 60, x0 + cw - 20, y0 + 135], fill=(225, 229, 235), outline=muted)
            for _ in range(10):
                dr.line([rng.randint(x0 + 24, x0 + cw - 24), rng.randint(y0 + 64, y0 + 130), rng.randint(x0 + 24, x0 + cw - 24), rng.randint(y0 + 64, y0 + 130)], fill=muted, width=2)
            dr.text((x0 + 48, y0 + 82), "".join(rng.choices("ABCDEFGHJKLMNPQ23456789", k=6)), fill=(25, 32, 44), font=f_lg)
        state = "degraded"
    elif kind == "login_modal":
        dr.rectangle([20, bar_h + 20, w - 20, h - 20], fill=(bg[0] // 2, bg[1] // 2, bg[2] // 2))
        mw, mh = min(w - 32, 380), min(h - 70, 280)
        x0, y0 = (w - mw) // 2, (h - mh) // 2
        dr.rectangle([x0, y0, x0 + mw, y0 + mh], fill=card, outline=accent, width=2)
        dr.text((x0 + 20, y0 + 18), rng.choice(["Sign in with OAuth", "Sign in to workspace", "SSO Login"]), fill=fg, font=f_lg)
        dr.rectangle([x0 + 20, y0 + 68, x0 + mw - 20, y0 + 104], outline=muted, width=2)
        dr.rectangle([x0 + 20, y0 + 118, x0 + mw - 20, y0 + 158], fill=accent)
        dr.text((x0 + 36, y0 + 130), rng.choice(["Continue with GitHub", "Sign In"]), fill=(255, 255, 255), font=f_md)
    elif kind == "error_page":
        is_500 = rng.random() < 0.55
        bg_err = (254, 240, 240) if not is_500 else (254, 236, 236)
        dr.rectangle([0, bar_h, w, h], fill=(42, 18, 22) if dark else bg_err)
        code = rng.choice(["500 Internal Server Error", "502 Bad Gateway", "503 Service Unavailable"]) if is_500 else "404 Page Not Found"
        col = (220, 38, 38) if is_500 else (217, 119, 6)
        dr.text((28, bar_h + 44), code, fill=col, font=f_lg)
        dr.text((28, bar_h + 92), "Upstream server failed." if is_500 else "Route not found.", fill=fg, font=f_md)
        state = "broken" if is_500 else "degraded"
    elif kind == "dashboard":
        sb = min(140, w // 3)
        dr.rectangle([0, bar_h, sb, h], fill=(15, 23, 42))
        for ri, nm in enumerate(["Overview", "Metrics", "Deploys", "Logs"]):
            dr.text((14, bar_h + 18 + ri * 30), nm, fill=(56, 189, 248) if ri == 0 else (148, 163, 184), font=f_sm)
        cx = sb + 16
        dr.rectangle([cx, bar_h + 18, w - 16, bar_h + 108], fill=card, outline=muted)
        dr.text((cx + 12, bar_h + 30), f"{rng.choice(['99.95% Uptime', 'Active Users: 14.2k', 'P95: 18ms'])}", fill=fg, font=f_lg)
        for b in range(6):
            bh = rng.randint(14, 40)
            bx = cx + 16 + b * 22
            dr.rectangle([bx, bar_h + 100 - bh, bx + 12, bar_h + 100], fill=accent)
    elif kind in ("terminal_err", "terminal_ok"):
        dr.rectangle([0, bar_h, w, h], fill=(15, 18, 26))
        lines = (
            ["$ cargo test --release", "thread 'main' panicked at src/engine.rs:42:", "assertion failed: left == right", "stack backtrace:"]
            if kind == "terminal_err"
            else ["$ cargo test --release", "test result: ok. 28 passed; 0 failed", "Finished in 1.42s"]
        )
        col = (248, 113, 113) if kind == "terminal_err" else (74, 222, 128)
        for li, ln in enumerate(lines):
            dr.text((16, bar_h + 20 + li * 26), ln, fill=col if li > 0 else (203, 213, 225), font=f_sm)
        state = "broken" if kind == "terminal_err" else "healthy"
    elif kind == "sidebar_toast":
        sw = max(80, w // 5)
        dr.rectangle([0, bar_h, sw, h], fill=card, outline=accent, width=2)
        tx0 = w - min(230, w - sw - 20) - 14
        dr.rectangle([tx0, h - 68, w - 14, h - 14], fill=(22, 163, 74), outline=(16, 185, 129), width=2)
        dr.text((tx0 + 12, h - 48), "Saved settings", fill=(255, 255, 255), font=f_sm)
    else:
        dr.rectangle([0, h - 96, w, h], fill=card, outline=accent, width=2)
        dr.text((20, h - 76), "We use cookies to improve your experience.", fill=fg, font=f_md)
        dr.rectangle([w - 130, h - 60, w - 20, h - 24], fill=accent)
        dr.text((w - 110, h - 48), "Accept", fill=(255, 255, 255), font=f_sm)
        state = "degraded"

    return img, state


def render_natural_scene(rng: random.Random) -> tuple[Image.Image, list[str], str]:
    w, h = rng.choice(ASPECTS)
    im = Image.new("RGB", (w, h), (135, 180, 235))
    dr = ImageDraw.Draw(im)
    if rng.random() < 0.5:
        # Sunset / mountain landscape
        for y in range(h):
            t = y / max(1, h - 1)
            dr.line([0, y, w, y], fill=(int(245 * (1 - 0.5 * t)), int(130 + 50 * (1 - t)), int(70 + 140 * t)))
        sr = min(w, h) // 7
        dr.ellipse([w // 2 - sr, int(h * 0.38) - sr, w // 2 + sr, int(h * 0.38) + sr], fill=(254, 240, 138))
        hor = int(h * 0.62)
        dr.polygon([(0, hor), (w // 3, int(h * 0.35)), (int(w * 0.65), hor)], fill=(58, 52, 110))
        dr.polygon([(w // 3, hor), (int(w * 0.75), int(h * 0.32)), (w, hor)], fill=(45, 42, 120))
        dr.rectangle([0, hor, w, h], fill=(30, 64, 150))
        return im, ["natural landscape", "sunset landscape", "natural scene"], "a natural landscape scene rather than a software UI or terminal"
    # Night city skyline
    dr.rectangle([0, 0, w, h], fill=(15, 23, 42))
    for _ in range(25):
        dr.point((rng.randint(4, w - 4), rng.randint(4, int(h * 0.45))), fill=(248, 250, 252))
    bx = 0
    while bx < w:
        bw = rng.randint(24, 52)
        bh = rng.randint(int(h * 0.25), int(h * 0.58))
        by = h - bh
        dr.rectangle([bx, by, bx + bw - 2, h], fill=(30, 41, 59))
        for wy in range(by + 8, h - 10, 14):
            for wx in range(bx + 5, bx + bw - 8, 10):
                if rng.random() > 0.4:
                    dr.rectangle([wx, wy, wx + 4, wy + 6], fill=(250, 204, 21))
        bx += bw
    return im, ["night city skyline", "city skyline", "natural scene"], "a night city skyline photo"


def build_vision_corpus(guard: LeakageGuard, n_total: int = 24_000, dry_run: bool = False) -> list[dict]:
    rng = random.Random(SEED)
    n_ui = 14 if dry_run else int(n_total * 0.72)
    n_nat = 6 if dry_run else n_total - n_ui
    records: list[dict] = []

    for i in range(n_ui):
        arch = UI_ARCHETYPES[i % len(UI_ARCHETYPES)]
        img, state = render_ui_image(arch["kind"], rng)
        lbl = rng.choice(arch["labels"])
        choices = [lbl] + arch["siblings"]
        rng.shuffle(choices)
        is_pos = (i % 2 == 0)
        q_target = arch["yn"] if is_pos else rng.choice([a["yn"] for a in UI_ARCHETYPES if a["kind"] != arch["kind"]] + ["a natural landscape scene rather than a software UI or terminal"])
        assert guard.check_one(lbl)[0]
        records.append({
            "pix": letterbox_clip(img),
            "choices": choices,
            "gold": choices.index(lbl),
            "yn_q": q_target,
            "yn_gold": 1 if is_pos else 0,
            "state": state,
        })

    for i in range(n_nat):
        img, lbls, yn_desc = render_natural_scene(rng)
        lbl = rng.choice(lbls)
        negs = ["captcha challenge", "terminal stack trace", "oauth login modal", "analytics dashboard", "error page"]
        choices = [lbl] + rng.sample(negs, 3)
        rng.shuffle(choices)
        is_pos = (i % 2 == 0)
        q_target = yn_desc if is_pos else rng.choice([a["yn"] for a in UI_ARCHETYPES])
        records.append({
            "pix": letterbox_clip(img),
            "choices": choices,
            "gold": choices.index(lbl),
            "yn_q": q_target,
            "yn_gold": 1 if is_pos else 0,
            "state": "healthy",
        })

    rng.shuffle(records)
    print(f"[vision_corpus] ui={n_ui} natural={n_nat} total={len(records)}", flush=True)
    return records


class VisionPairDataset(Dataset):
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        r = self.records[idx]
        return {
            "pix": r["pix"],
            "choices": r["choices"],
            "gold": r["gold"],
            "yn_q": r["yn_q"],
            "yn_gold": r["yn_gold"],
            "state": r["state"],
        }


def encode_clip_texts(tok, texts: list[str], device):
    enc = tok(texts, padding="max_length", truncation=True, max_length=CLIP_SEQ, return_tensors="pt")
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def train_vision(model: nn.Module, tok, train_recs: list[dict], device, epochs: int = 5, batch_size: int = 64, lr: float = 1.5e-5, anchor: nn.Module | None = None) -> None:
    ds = VisionPairDataset(train_recs)
    dl = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, collate_fn=lambda b: b)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(dl) * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    state_prompts = ["visual state: healthy", "visual state: degraded", "visual state: broken"]
    state_map = {"healthy": 0, "degraded": 1, "broken": 2}

    model.train()
    if anchor is not None:
        anchor.eval()
    step = 0
    for ep in range(epochs):
        run_loss = 0.0
        for batch in dl:
            pix = torch.from_numpy(np.stack([b["pix"] for b in batch])).to(device)
            bsz = len(batch)

            pos_prompts = [b["choices"][b["gold"]] for b in batch]
            sib_prompts, sib_spans = [], []
            for b in batch:
                s = len(sib_prompts)
                sib_prompts.extend(b["choices"])
                sib_spans.append((s, len(sib_prompts), b["gold"]))

            yn_prompts = []
            for b in batch:
                q = b["yn_q"]
                yn_prompts.append(f"a screenshot or photo of {q}")
                yn_prompts.append(f"an unrelated image without {q}")

            uniq = list(dict.fromkeys(pos_prompts + sib_prompts + yn_prompts + state_prompts))
            t_idx = {t: i for i, t in enumerate(uniq)}
            t_ids, t_mask = encode_clip_texts(tok, uniq, device)

            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_all = model(input_ids=t_ids, attention_mask=t_mask, pixel_values=pix).logits_per_image.float()
            else:
                logits_all = model(input_ids=t_ids, attention_mask=t_mask, pixel_values=pix).logits_per_image.float()

            p_cols = torch.tensor([t_idx[t] for t in pos_prompts], device=device)
            infonce_logits = logits_all[:, p_cols]
            targets = torch.arange(bsz, device=device)
            loss_nce = 0.5 * (F.cross_entropy(infonce_logits, targets) + F.cross_entropy(infonce_logits.t(), targets))

            state_cols = torch.tensor([t_idx[s] for s in state_prompts], device=device)
            state_targets = torch.tensor([state_map[b["state"]] for b in batch], device=device, dtype=torch.long)
            loss_state = F.cross_entropy(logits_all[:, state_cols], state_targets)

            loss_sib = logits_all.new_tensor(0.0)
            loss_yn = logits_all.new_tensor(0.0)
            for row_i, (b, (s, e, g)) in enumerate(zip(batch, sib_spans)):
                cols = torch.tensor([t_idx[t] for t in sib_prompts[s:e]], device=device)
                sib_l = logits_all[row_i, cols]
                loss_sib = loss_sib + F.cross_entropy(sib_l.unsqueeze(0), sib_l.new_tensor([g], dtype=torch.long))

                q = b["yn_q"]
                diff = logits_all[row_i, t_idx[f"a screenshot or photo of {q}"]] - logits_all[row_i, t_idx[f"an unrelated image without {q}"]]
                loss_yn = loss_yn + F.binary_cross_entropy_with_logits(diff, logits_all.new_tensor(float(b["yn_gold"])))

            loss_anchor = logits_all.new_tensor(0.0)
            if anchor is not None and step % 4 == 0:
                with torch.no_grad():
                    a_logits = anchor(input_ids=t_ids, attention_mask=t_mask, pixel_values=pix).logits_per_image.float()
                loss_anchor = F.mse_loss(logits_all, a_logits) * 0.05

            loss = 0.25 * loss_nce + 0.35 * (loss_sib / bsz) + 0.20 * (loss_yn / bsz) + 0.15 * loss_state + 0.05 * loss_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += float(loss.detach().cpu())
            step += 1
            if step % 100 == 0 or step == total_steps:
                print(f"[vision_train] ep={ep+1} step={step}/{total_steps} loss={run_loss/max(1, min(100, step)):.4f}", flush=True)
                run_loss = 0.0


class UnifiedCLIPWrapper(nn.Module):
    def __init__(self, clip_model: nn.Module):
        super().__init__()
        self.clip = clip_model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor):
        return self.clip(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values).logits_per_image


def export_vision_fp32(model: nn.Module, tok, out_vis_dir: Path) -> Path:
    out_vis_dir.mkdir(parents=True, exist_ok=True)
    tok.backend_tokenizer.save(str(out_vis_dir / "tokenizer.json"))
    fp32_path = out_vis_dir / "model_fp32.onnx"
    wrapper = UnifiedCLIPWrapper(model).eval().cpu().float()
    torch.onnx.export(
        wrapper,
        (torch.zeros((2, CLIP_SEQ), dtype=torch.long), torch.ones((2, CLIP_SEQ), dtype=torch.long), torch.zeros((1, 3, CLIP_SIZE, CLIP_SIZE), dtype=torch.float32)),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "pixel_values"],
        output_names=["logits_per_image"],
        dynamic_axes={"input_ids": {0: "n_text"}, "attention_mask": {0: "n_text"}, "pixel_values": {0: "batch_img"}, "logits_per_image": {0: "batch_img", 1: "n_text"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return fp32_path


def eval_vision_onnx(onnx_path: Path, tok, val_recs: list[dict]):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    decide_items, score_items, yn_items = [], [], []
    correct = 0
    state_prompts = ["visual state: healthy", "visual state: degraded", "visual state: broken"]
    state_map = {"healthy": 0, "degraded": 1, "broken": 2}

    for r in val_recs:
        pix = r["pix"][None, ...]
        prompts = r["choices"] + state_prompts + [f"a screenshot or photo of {r['yn_q']}", f"an unrelated image without {r['yn_q']}"]
        enc = tok(prompts, padding="max_length", truncation=True, max_length=CLIP_SEQ, return_tensors="np")
        logits = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64), "pixel_values": pix})[0][0]
        k = len(r["choices"])
        d_logits = logits[:k]
        s_logits = logits[k : k + 3]
        correct += int(int(np.argmax(d_logits)) == r["gold"])
        decide_items.append((d_logits.tolist(), r["gold"]))
        score_items.append((s_logits.tolist(), state_map[r["state"]]))
        yn_items.append((float(logits[k + 3] - logits[k + 4]), r["yn_gold"]))

    return correct / max(1, len(val_recs)), decide_items, score_items, yn_items


def quantize_vision_best(fp32_path: Path, tok, val_recs: list[dict], out_vis_dir: Path):
    prep_path = out_vis_dir / "model_prep.onnx"
    i8_path = out_vis_dir / "model_i8.onnx"
    src_for_quant = prep_path
    try:
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
    except Exception as e:
        print(f"[vision_warn] quant_pre_process skipped ({e})")
        src_for_quant = fp32_path

    fp32_acc, _, _, _ = eval_vision_onnx(fp32_path, tok, val_recs)
    configs = [
        ("quint8_mg_g_pt", QuantType.QUInt8, False, ["MatMul", "Gemm", "Gather"]),
        ("quint8_mg_g_pc", QuantType.QUInt8, True, ["MatMul", "Gemm", "Gather"]),
        ("quint8_mg_pt", QuantType.QUInt8, False, ["MatMul", "Gemm"]),
    ]
    best = None
    for name, qtype, per_ch, ops in configs:
        raw_c = out_vis_dir / f"raw_{name}.onnx"
        opt_c = out_vis_dir / f"opt_{name}.onnx"
        quantize_dynamic(
            model_input=str(src_for_quant),
            model_output=str(raw_c),
            weight_type=qtype,
            per_channel=per_ch,
            op_types_to_quantize=ops,
            extra_options={"MatMulConstBOnly": True},
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.optimized_model_filepath = str(opt_c)
        ort.InferenceSession(str(raw_c), sess_options=opts, providers=["CPUExecutionProvider"])
        if raw_c.exists():
            raw_c.unlink()
        acc, dec, sc, yn = eval_vision_onnx(opt_c, tok, val_recs)
        diff = abs(acc - fp32_acc)
        sz = opt_c.stat().st_size
        print(f"[vision_quant] {name}: acc={acc:.4f} (fp32={fp32_acc:.4f}, diff={diff:.4f}) bytes={sz}", flush=True)
        if best is None or (diff < best[0]) or (diff == best[0] and sz < best[1]):
            best = (diff, sz, name, opt_c, acc, dec, sc, yn)

    _, _, best_name, best_c, best_acc, best_dec, best_sc, best_yn = best
    if i8_path.exists():
        i8_path.unlink()
    best_c.rename(i8_path)
    for name, _, _, _ in configs:
        c = out_vis_dir / f"opt_{name}.onnx"
        if c.exists():
            c.unlink()
    if prep_path.exists():
        prep_path.unlink()
    print(f"[vision_pick] {best_name} (acc={best_acc:.4f}, bytes={i8_path.stat().st_size})", flush=True)
    return i8_path, fp32_acc, best_acc, best_dec, best_sc, best_yn


def fit_vision_cal(decide_items: list, score_items: list, yn_items: list) -> dict:
    def _best_t(items):
        bt, bn = 1.0, 1e9
        for t in np.linspace(0.3, 4.0, 75):
            nll = 0.0
            for logits, g in items:
                arr = np.array(logits, dtype=np.float64) / t
                arr -= arr.max()
                p = np.exp(arr) / np.exp(arr).sum()
                nll -= np.log(max(p[g], 1e-9))
            if nll < bn:
                bn, bt = nll, float(t)
        return round(bt, 4)

    xs = np.array([x for x, _ in yn_items], dtype=np.float64)
    ys = np.array([y for _, y in yn_items], dtype=np.float64)
    best_yn = (1e9, 1.0, 0.0)
    for a in np.linspace(0.2, 3.0, 57):
        for b in np.linspace(-2.0, 2.0, 41):
            z = np.clip(a * xs + b, -12.0, 12.0)
            p = 1.0 / (1.0 + np.exp(-z))
            nll = -np.mean(ys * np.log(np.clip(p, 1e-7, 1.0)) + (1 - ys) * np.log(np.clip(1 - p, 1e-7, 1.0)))
            if nll < best_yn[0]:
                best_yn = (nll, float(a), float(b))
    _, platt_a, platt_b = best_yn
    yn_acc = float(np.mean((platt_a * xs + platt_b >= 0.0) == (ys > 0.5)))

    return {
        "VISION_TEMP_DECIDE": _best_t(decide_items),
        "VISION_TEMP_SCORE": _best_t(score_items),
        "VISION_PLATT_A": round(platt_a, 4),
        "VISION_PLATT_B": round(platt_b, 4),
        "val_yn_acc": round(yn_acc, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind-suite", default="benchmarks/blind_v20/suite.jsonl")
    ap.add_argument("--out-dir", default="dist_weights/opt_v20")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-total", type=int, default=24_000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    set_seed(SEED)
    out_dir = Path(args.out_dir)
    vis_dir = out_dir / "vision"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[vision_device] {device}", flush=True)

    guard = LeakageGuard(args.blind_suite, jaccard_thresh=0.25)
    recs = build_vision_corpus(guard, n_total=args.n_total, dry_run=args.dry_run)
    val_n = max(4, min(1500, int(len(recs) * 0.08)))
    val_recs = recs[:val_n]
    train_recs = recs[val_n:]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    model = AutoModel.from_pretrained(BASE_MODEL).float().to(device)
    anchor = copy.deepcopy(model).eval().to(device)
    for p in anchor.parameters():
        p.requires_grad_(False)

    epochs = 1 if args.dry_run else args.epochs
    train_vision(model, tok, train_recs, device=device, epochs=epochs, batch_size=args.batch_size, anchor=anchor)
    del anchor

    fp32_path = export_vision_fp32(model, tok, vis_dir)
    i8_path, fp32_acc, i8_acc, decide_items, score_items, yn_items = quantize_vision_best(fp32_path, tok, val_recs, vis_dir)
    drop = abs(i8_acc - fp32_acc)
    i8_bytes = i8_path.stat().st_size
    print(f"[vision_eval] fp32_acc={fp32_acc:.4f} i8_acc={i8_acc:.4f} diff={drop:.4f} i8_bytes={i8_bytes}")
    if not args.dry_run:
        assert drop <= 0.005, f"vision INT8 drop {drop:.4f} exceeds 0.5%!"

    cal_vis = fit_vision_cal(decide_items, score_items, yn_items)
    cal_vis["val_acc_fp32"] = round(fp32_acc, 4)
    cal_vis["val_acc_i8"] = round(i8_acc, 4)
    cal_vis["model_i8_bytes"] = i8_bytes

    cal_path = out_dir / "calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
    cal["vision"] = cal_vis
    cal_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")

    if fp32_path.exists():
        fp32_path.unlink()
    print(f"[done] vision artifacts in {vis_dir}, calibration -> {cal_path}")


if __name__ == "__main__":
    main()
