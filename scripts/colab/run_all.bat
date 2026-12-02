@echo off
setlocal
cd /d C:\Users\fy2ne\Music\Weavetab\gate
set COLAB="C:\Users\fy2ne\.local\bin\colab.exe"
set COLAB_CLI_MAX_RETRIES=1

echo === 0/5 Provisioning Colab L4 (fallback T4) ===
%COLAB% new -s gate --gpu L4
if errorlevel 1 %COLAB% new -s gate --gpu T4
if errorlevel 1 goto cleanup

echo === 1/5 Installing packages and uploading scripts ===
%COLAB% install -s gate onnxruntime onnx datasets scipy transformers tokenizers pillow accelerate
if errorlevel 1 goto cleanup
%COLAB% upload -s gate benchmarks\blind_v20\suite.jsonl /content/suite.jsonl
%COLAB% upload -s gate scripts\colab\leakage_guard.py /content/leakage_guard.py
%COLAB% upload -s gate scripts\colab\train_text_v20.py /content/train_text_v20.py
%COLAB% upload -s gate scripts\colab\train_vision_v20.py /content/train_vision_v20.py

echo === 2/5 Dry run on Colab ===
%COLAB% exec -s gate --timeout 0 -f scripts\colab\run_dry.py
if errorlevel 1 goto cleanup

echo === 3/5 Full A100 distillation (Qwen3-14B + DeBERTa-v3-Large -> Gate v2.0) ===
%COLAB% exec -s gate --timeout 0 -f scripts\colab\run_full.py
if errorlevel 1 goto cleanup

echo === 4/5 Downloading v2.0 weights ===
if not exist dist_weights\opt_v20\text mkdir dist_weights\opt_v20\text
if not exist dist_weights\opt_v20\vision mkdir dist_weights\opt_v20\vision
%COLAB% download -s gate /content/opt_v20/text/model_i8.onnx dist_weights\opt_v20\text\model_i8.onnx
%COLAB% download -s gate /content/opt_v20/text/tokenizer.json dist_weights\opt_v20\text\tokenizer.json
%COLAB% download -s gate /content/opt_v20/vision/model_i8.onnx dist_weights\opt_v20\vision\model_i8.onnx
%COLAB% download -s gate /content/opt_v20/vision/tokenizer.json dist_weights\opt_v20\vision\tokenizer.json
%COLAB% download -s gate /content/opt_v20/calibration.json dist_weights\opt_v20\calibration.json

:cleanup
echo === 5/5 Stopping Colab VM ===
%COLAB% stop -s gate
%COLAB% usage
