# LoRA Finetuning Demo — FNOL → JSON

Train a small LoRA adapter on top of an open LLM so that it reliably converts unstructured
German insurance damage reports into a fixed JSON schema.

> 📖 For the full educational write-up of how this demo was built and what to take
> away from it, see **[`demo use case.md`](./demo%20use%20case.md)**.

---

## What runs on this machine (current state)

| Script | Stack | Status |
|---|---|---|
| **`train.py`** | Unsloth (Llama-3.1-8B, 4-bit) | Reference for x86_64/RTX-class GPUs — **does not run on this GB10/aarch64 box** |
| **`train_hf.py`** | HuggingFace `transformers` + `peft` + `trl` (Qwen2.5-7B, 4-bit) | ✅ tested 2026-05-05, 4:52 min for 60 steps |
| `inference.py` | Unsloth | reference, doesn't run here |
| **`inference_hf.py`** | HF + PEFT | ✅ probes adapter against unseen eval samples |
| `compare.py` / `validate.py` / `export_gguf.py` | Unsloth | reference, don't run here |
| **`compare_hf.py`** | HF + PEFT | base vs LoRA-tuned on the same prompt |
| **`validate_hf.py`** | HF + PEFT | full eval-set: JSON-validity rate + field-level accuracy |
| **`export_gguf_hf.py`** | calls llama.cpp's `convert_lora_to_gguf.py` | LoRA → GGUF for use with llama-server |
| `data_prep.py` | stdlib only | ✅ runs anywhere |
| `LoRA_Finetuning_Demo.ipynb` | Unsloth | original tutorial notebook |

The Unsloth-based files are kept as the upstream reference; the `*_hf.py` files are the
working adaptation for **NVIDIA GB10 / aarch64 / CUDA 13** (ThinkStation PGX).

---

## Hardware & environment (this box)

- ThinkStation PGX, **NVIDIA GB10** (Grace Blackwell), **aarch64**
- CUDA 13.0, driver 580.142
- Python venv with PyTorch 2.9+cu130, transformers 4.56,
  trl 0.19, peft 0.17, bitsandbytes 0.48 — all ARM64-native, no Unsloth, no xformers

Why the original Unsloth recipe doesn't work here: Unsloth's Triton kernels and the
old `xformers<0.0.27` / `bitsandbytes<0.45` versions have no ARM64 / Blackwell wheels.
See `demo use case.md` §2 for the full write-up.

---

## Quick start (working path)

From this directory:

```bash
# 0) Free VRAM if needed (the local llama-server holds ~66 GB by default)
sudo systemctl stop llama-qwen3.service

# 1) Split testdatasets.json into 80/20 train/eval (skip if dataset_*.jsonl exist)
python data_prep.py

# 2) Train LoRA adapter (~5 min, peak 12.9 GB VRAM)
python -u train_hf.py | tee train.log

# 3) Probe 5 unseen eval samples
python inference_hf.py 5

# 4) Full eval metrics
python validate_hf.py

# 5) Before/after comparison on a single prompt
python compare_hf.py

# 6) Export LoRA to GGUF for llama.cpp (optional)
python export_gguf_hf.py

# 7) Restart the inference service when done
sudo systemctl start llama-qwen3.service
```

---

## Outputs

After a successful training run:

- `lora_model/adapter_model.safetensors` — trained adapter (~155 MB)
- `lora_model/adapter_config.json`, tokenizer files, chat template
- `outputs/checkpoint-60/` — full Trainer state (resumable)
- `train.log` — full stdout

---

## Reference results (2026-05-05)

| Metric | Value |
|---|---|
| Base model | Qwen/Qwen2.5-7B-Instruct (4-bit nf4) |
| Trainable params | 40.4 M / 7.66 B (0.53 %) |
| Steps × epochs | 60 × 5 |
| Wall-clock | 4:52 min |
| Train-loss | 2.81 → 0.38 |
| Eval-loss | 1.08 → 0.62 |
| Token accuracy | 62 % → 91 % |
| Peak VRAM | 12.9 GB |
| Inference probe | 5/5 valid JSON, all schema fields populated |

---

## Notes on the original (Unsloth) variant

If you copy this demo to an x86_64 box with an RTX-class GPU, the `train.py` /
`inference.py` / `compare.py` / `validate.py` / `export_gguf.py` scripts and the
`.ipynb` are the upstream Unsloth versions and should work with the install recipe
you'll find inside them. They are kept here unchanged so this demo can move between
machines without rewriting from scratch.
