import os, subprocess, sys
os.chdir("/content")
runs = [
    ("train_text_v20.py", ["--blind-suite", "/content/suite.jsonl", "--out-dir", "/content/opt_v20", "--epochs", "3"]),
    ("train_vision_v20.py", ["--blind-suite", "/content/suite.jsonl", "--out-dir", "/content/opt_v20", "--n-total", "10000", "--epochs", "3"]),
]
for s, extra in runs:
    print(f"=== FULL RUN {s} ===", flush=True)
    p = subprocess.Popen(
        [sys.executable, "-u", f"/content/{s}"] + extra,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"{s} failed with {p.returncode}")
print("FULL RUN PASSED", flush=True)
