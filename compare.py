import torch
from unsloth import FastLanguageModel
from transformers import TextStreamer

def run_inference(model_name, prompt, is_lora=False):
    max_seq_length = 2048
    dtype = None
    load_in_4bit = True

    print(f"\n{'='*20} LOADING: {model_name} {'='*20}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )
    FastLanguageModel.for_inference(model)

    messages = [
        {"role": "system", "content": "Du bist ein präziser Extraktions-Assistent. Antworte ausschließlich in validem JSON gemäß diesem Schema: {schaden_kategorie, datum, ort, kurzbeschreibung, verletzungen_vorhanden, policennummer}."},
        {"role": "user", "content": prompt}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize = True,
        add_generation_prompt = True,
        return_tensors = "pt",
    ).to("cuda")

    print(f"\n--- Output from {model_name} ---")
    # We generate without a streamer first to capture it, then print it
    with torch.no_grad():
        outputs = model.generate(input_ids = inputs, max_new_tokens = 128, temperature = 0.1)
    
    response = tokenizer.batch_decode(outputs[:, inputs.shape[1]:], skip_special_tokens=True)[0]
    print(response)
    print(f"{'-'*60}\n")
    
    # Free VRAM for the next model
    del model
    del tokenizer
    torch.cuda.empty_cache()
    return response

if __name__ == "__main__":
    test_prompt = "Gestern ist mir in Berlin mein Laptop aus der Tasche gefallen. Display ist Schrott. Police EL-123."
    
    # 1. THE BEFORE: Base Model
    before_output = run_inference("unsloth/Meta-Llama-3.1-8B-Instruct", test_prompt)
    
    # 2. THE AFTER: Your Fine-tuned Model (only works if you have run train.py)
    try:
        after_output = run_inference("lora_model", test_prompt, is_lora=True)
        
        print("\n" + "#"*30)
        print("SUMMARY OF IMPROVEMENT:")
        print("#"*30)
        print(f"BEFORE (Base): {before_output[:100]}...")
        print(f"AFTER (LoRA):  {after_output}")
        print("#"*30)
        
    except Exception as e:
        print("\n[!] Could not load 'lora_model'. Did you run 'python train.py' first?")
