"""
LoRA SFT for FNOL→JSON, adapted for ThinkStation PGX (GB10 / aarch64 / CUDA 13).
Plain HuggingFace stack — no Unsloth, no xformers.

Run from this directory with:
    python train_hf.py
"""
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MAX_LENGTH = 2048

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model.config.use_cache = False
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


class VisualValidationCallback(TrainerCallback):
    """Every 20 steps, run a sample inference so you can watch the model learn."""
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.probe = "Extrahiere JSON: 'Unfall am 25.04.2026 in Berlin, BMW gegen Baum, keine Verletzten, Police 12345'"

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 0 or state.global_step % 20 != 0:
            return
        print(f"\n--- Transparency Check (Step {state.global_step}) ---")
        self.model.eval()
        messages = [{"role": "user", "content": self.probe}]
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
        ).to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs, max_new_tokens=96, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        response = self.tokenizer.batch_decode(
            outputs[:, inputs.shape[1]:], skip_special_tokens=True,
        )[0]
        print(f"Sample Output: {response}")
        print("-------------------------------------------\n")
        self.model.train()


def format_messages(examples):
    texts = [
        tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        for msg in examples["messages"]
    ]
    return {"text": texts}


train_dataset = load_dataset("json", data_files="dataset_train.jsonl", split="train").map(
    format_messages, batched=True, remove_columns=["messages"],
)
eval_dataset = load_dataset("json", data_files="dataset_eval.jsonl", split="train").map(
    format_messages, batched=True, remove_columns=["messages"],
)

sft_config = SFTConfig(
    output_dir="outputs",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    max_steps=60,
    learning_rate=2e-4,
    bf16=True,
    fp16=False,
    logging_steps=1,
    eval_strategy="steps",
    eval_steps=10,
    optim="adamw_8bit",
    warmup_steps=5,
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
    report_to="none",
    dataset_text_field="text",
    max_length=MAX_LENGTH,
    packing=False,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)

trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
    callbacks=[VisualValidationCallback(model, tokenizer)],
)

gpu = torch.cuda.get_device_properties(0)
print(f"GPU: {gpu.name} | total memory: {gpu.total_memory / 1e9:.1f} GB")
print(f"VRAM reserved before train: {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")

trainer.train()

print(f"Peak VRAM reserved: {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
trainer.save_model("lora_model")
tokenizer.save_pretrained("lora_model")
print("Saved LoRA adapter to ./lora_model")
