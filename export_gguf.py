from unsloth import FastLanguageModel
import torch

def export_to_gguf(model_path="lora_model", output_path="final_model_q4_k_m"):
    print(f"Loading and merging model for GGUF export...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_path,
        max_seq_length = 2048,
        load_in_4bit = True,
    )

    # Export to GGUF
    # quantization_method options: "q4_k_m", "q5_k_m", "q8_0", "f16"
    model.save_pretrained_gguf(output_path, tokenizer, quantization_method = "q4_k_m")
    print(f"Model exported to {output_path} as GGUF.")

if __name__ == "__main__":
    export_to_gguf()
