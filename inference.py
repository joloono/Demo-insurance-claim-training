from unsloth import FastLanguageModel
import torch
from transformers import TextStreamer

max_seq_length = 2048
dtype = None
load_in_4bit = True

# 1. Load the model and the adapter
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "lora_model", # Loads our fine-tuned adapter
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)
FastLanguageModel.for_inference(model)

# 2. Prepare the prompt
messages = [
    {"role": "user", "content": "Extrahiere die Daten aus dieser Schadensmeldung in JSON: 'Bin heute morgen in der Hamburger Innenstadt gegen einen Poller gefahren. Die vordere Stoßstange ist Schrott. Mein Nacken tut etwas weh. Polizzennummer: 12345.'"}
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize = True,
    add_generation_prompt = True,
    return_tensors = "pt",
).to("cuda")

# 3. Generate
print("\n--- Model Output ---")
text_streamer = TextStreamer(tokenizer, skip_prompt = True)
_ = model.generate(input_ids = inputs, streamer = text_streamer, max_new_tokens = 128, temperature = 0.1)
print("\n--- End of Output ---")
