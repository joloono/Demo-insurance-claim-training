"""
Before/After comparison: base Qwen2.5-7B-Instruct vs the LoRA-tuned version.
Same prompt to both, see how the fine-tuning changed the output.
"""
import gc, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = "./lora_model"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

SYSTEM = ("Du bist ein präziser Extraktions-Assistent. Antworte ausschließlich "
          "in validem JSON gemäß diesem Schema: {schaden_kategorie, datum, ort, "
          "kurzbeschreibung, verletzungen_vorhanden, policennummer}.")
PROMPT = "Gestern ist mir in Berlin mein Laptop aus der Tasche gefallen. Display ist Schrott. Police EL-123."


def run(label, attach_lora):
    print(f"\n{'='*20} {label} {'='*20}")
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16,
    )
    if attach_lora:
        model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()

    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": PROMPT}]
    inputs = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids=inputs, max_new_tokens=128, do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    response = tok.batch_decode(out[:, inputs.shape[1]:], skip_special_tokens=True)[0]
    print(response)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return response


before = run("BEFORE — base Qwen2.5-7B-Instruct", attach_lora=False)
after  = run("AFTER  — base + LoRA adapter",      attach_lora=True)

print("\n" + "#"*60)
print("BEFORE:", before[:200])
print("AFTER: ", after[:200])
print("#"*60)
