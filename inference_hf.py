"""
Probe the fine-tuned LoRA adapter on unseen eval samples.
Loads base Qwen2.5-7B-Instruct in 4-bit, attaches the LoRA from ./lora_model,
and prints prompt / expected / generated for N samples.
"""
import json, random, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = "./lora_model"
EVAL_FILE = "dataset_eval.jsonl"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

print("Loading base model (4-bit)...")
base = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16,
)
print("Attaching LoRA adapter...")
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()

with open(EVAL_FILE) as f:
    samples = [json.loads(l) for l in f]
random.seed(42)
picks = random.sample(samples, min(N, len(samples)))

for i, ex in enumerate(picks, 1):
    prompt_msgs = ex["messages"][:-1]   # system + user
    expected = ex["messages"][-1]["content"]
    user_text = next((m["content"] for m in prompt_msgs if m["role"] == "user"), "")

    inputs = tok.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids=inputs, max_new_tokens=256, do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    generated = tok.batch_decode(out[:, inputs.shape[1]:], skip_special_tokens=True)[0]

    print(f"\n========== Sample {i}/{len(picks)} ==========")
    print("FNOL:     ", user_text[:300])
    print("EXPECTED: ", expected[:300])
    print("GENERATED:", generated[:400])
    try:
        gen_clean = generated.strip()
        if gen_clean.startswith("```"):
            gen_clean = gen_clean.split("```")[1]
            if gen_clean.startswith("json"):
                gen_clean = gen_clean[4:]
        json.loads(gen_clean.strip())
        print("JSON valid: YES")
    except Exception as e:
        print(f"JSON valid: NO ({type(e).__name__})")
