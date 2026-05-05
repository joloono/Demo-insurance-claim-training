"""
Export the trained LoRA adapter to GGUF for use with llama.cpp.

Two paths:
  (A) LoRA-only GGUF (small, applied at runtime alongside base GGUF) — recommended
  (B) Merge LoRA into base, then convert the full merged model

This script does (A) — calls llama.cpp's convert_lora_to_gguf.py on ./lora_model.
For (B), see the comment block at the bottom.
"""
import os, subprocess, sys
from pathlib import Path

ADAPTER = Path("lora_model")
LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "../llama.cpp"))
LLAMA_CPP_CONVERTER = LLAMA_CPP_DIR / "src" / "convert_lora_to_gguf.py"
OUT = Path("lora_model.gguf")

if not ADAPTER.exists():
    sys.exit(f"Adapter not found at {ADAPTER}. Run train_hf.py first.")
if not LLAMA_CPP_CONVERTER.exists():
    sys.exit(
        f"llama.cpp converter not found at {LLAMA_CPP_CONVERTER}.\n"
        f"Set LLAMA_CPP_DIR=/path/to/llama.cpp or symlink it next to this repo."
    )

cmd = [
    sys.executable,
    str(LLAMA_CPP_CONVERTER),
    str(ADAPTER),
    "--outfile", str(OUT),
    "--outtype", "f16",
]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)
print(f"\n✓ LoRA GGUF written to {OUT}")
print(
    "\nUse with llama-server / llama-cli:\n"
    "  llama-server --model <base-qwen2.5-7b.gguf> --lora ./lora_model.gguf ...\n"
)

# ----------------------------------------------------------------------
# Path (B) — merge then convert (only if you need a single standalone GGUF):
#
#   from transformers import AutoModelForCausalLM, AutoTokenizer
#   from peft import PeftModel
#   import torch
#   base = AutoModelForCausalLM.from_pretrained(
#       "Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.bfloat16, device_map="cpu",
#   )
#   merged = PeftModel.from_pretrained(base, "./lora_model").merge_and_unload()
#   merged.save_pretrained("merged_model")
#   AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct").save_pretrained("merged_model")
#
# Then on the shell:
#   python "$LLAMA_CPP_DIR/src/convert_hf_to_gguf.py" merged_model \
#       --outfile merged.gguf --outtype f16
#   "$LLAMA_CPP_DIR/install/bin/llama-quantize" merged.gguf merged_q4_k_m.gguf q4_k_m
# ----------------------------------------------------------------------
