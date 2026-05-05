from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments, TrainerCallback
from datasets import load_dataset
from unsloth.chat_templates import get_chat_template
import os

# 1. Configuration
max_seq_length = 2048
dtype = None 
load_in_4bit = True

# 2. Model & LoRA Setup
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Meta-Llama-3.1-8B-Instruct",
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# 3. Custom Callback for "In-Training Transparency"
class VisualValidationCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step > 0 and state.global_step % 20 == 0:
            print(f"\n--- Transparency Check (Step {state.global_step}) ---")
            # Run a quick inference
            FastLanguageModel.for_inference(model)
            instruction = "Extrahiere JSON: 'Unfall am 25.04.2026 in Berlin, BMW gegen Baum, keine Verletzten, Police 12345'"
            messages = [{"role": "user", "content": instruction}]
            inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
            
            with torch.no_grad():
                outputs = model.generate(input_ids=inputs, max_new_tokens=64, use_cache=True)
            
            response = tokenizer.batch_decode(outputs[:, inputs.shape[1]:], skip_special_tokens=True)[0]
            print(f"Sample Output: {response}")
            print("-------------------------------------------\n")
            FastLanguageModel.for_training(model) # Switch back to training mode

# 4. Data Formatting
tokenizer = get_chat_template(tokenizer, chat_template = "llama-3.1")
def formatting_prompts_func(examples):
    texts = [tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False) for msg in examples["messages"]]
    return {"text": texts}

train_dataset = load_dataset("json", data_files="dataset_train.jsonl", split="train").map(formatting_prompts_func, batched = True)
eval_dataset = load_dataset("json", data_files="dataset_eval.jsonl", split="train").map(formatting_prompts_func, batched = True)

# 5. Training with Pro-Logging
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = train_dataset,
    eval_dataset = eval_dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    callbacks=[VisualValidationCallback()], # Add our transparency callback
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        max_steps = 60,
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        evaluation_strategy = "steps",
        eval_steps = 10,
        optim = "adamw_8bit",
        output_dir = "outputs",
        report_to = "tensorboard", # Local visual logging
        logging_dir = "./logs",    # Where tensorboard data goes
    ),
)

# Show VRAM stats before start
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
print(f"GPU: {gpu_stats.name}. Max memory: {gpu_stats.total_memory / 1024 / 1024 / 1024} GB.")
print(f"Initial VRAM reserved: {start_gpu_memory} GB.")

trainer.train()

# Final Stats
used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
print(f"Peak VRAM reserved during training: {used_memory} GB.")
model.save_pretrained_lora("lora_model")
tokenizer.save_pretrained("lora_model")
