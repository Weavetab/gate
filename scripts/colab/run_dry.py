import os, subprocess, sys
os.chdir("/content")
print("FILES:", sorted(os.listdir("/content")), flush=True)
for s in ("train_text_v20.py", "train_vision_v20.py"):
    print(f"=== DRY RUN {s} ===", flush=True)
    r = subprocess.run(
        [sys.executable, f"/content/{s}", "--blind-suite", "/content/suite.jsonl", "--out-dir", "/content/opt_v20_dry", "--dry-run"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    print(r.stdout, flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"{s} failed with {r.returncode}")
print("DRY RUN PASSED", flush=True)
