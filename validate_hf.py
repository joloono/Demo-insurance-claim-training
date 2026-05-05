"""
Full evaluation across dataset_eval.jsonl:
  - JSON-validity rate
  - Field-level accuracy (schema keys must match, values normalized)
"""
import json, torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = "./lora_model"
EVAL_FILE = "dataset_eval.jsonl"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

print(f"Loading {BASE} + LoRA from {ADAPTER}")
base = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16,
)
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()

with open(EVAL_FILE, encoding="utf-8") as f:
    test_data = [json.loads(l) for l in f]

valid_json = 0
correct, total = 0, 0

for entry in tqdm(test_data, desc="eval"):
    prompt_msgs = entry["messages"][:-1]
    truth = json.loads(entry["messages"][-1]["content"])

    inputs = tok.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids=inputs, max_new_tokens=192, do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    text = tok.batch_decode(out[:, inputs.shape[1]:], skip_special_tokens=True)[0].strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    text = text.strip()

    try:
        pred = json.loads(text)
        valid_json += 1
        for k, v in truth.items():
            total += 1
            if k in pred and str(pred[k]).strip().lower() == str(v).strip().lower():
                correct += 1
    except json.JSONDecodeError:
        total += len(truth)

print("\n--- Validation Results ---")
print(f"Samples evaluated:     {len(test_data)}")
print(f"Valid JSON Rate:       {valid_json / len(test_data) * 100:.2f}%")
print(f"Field-level Accuracy:  {correct / total * 100:.2f}%  ({correct}/{total})")
print("--------------------------")
