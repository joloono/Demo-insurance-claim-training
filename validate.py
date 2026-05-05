import json
import torch
from unsloth import FastLanguageModel
from tqdm import tqdm

def calculate_accuracy(model_path="lora_model", test_file="dataset_eval.jsonl"):
    print(f"Loading model for validation: {model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_path,
        max_seq_length = 2048,
        load_in_4bit = True,
    )
    FastLanguageModel.for_inference(model)

    with open(test_file, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f]

    correct_fields = 0
    total_fields = 0
    valid_json_count = 0

    for entry in tqdm(test_data):
        messages = entry["messages"][:-1] # All except the assistant response
        ground_truth = json.loads(entry["messages"][-1]["content"])
        
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize = True,
            add_generation_prompt = True,
            return_tensors = "pt",
        ).to("cuda")

        with torch.no_grad():
            outputs = model.generate(input_ids = inputs, max_new_tokens = 128, use_cache = True)
        
        prediction_text = tokenizer.batch_decode(outputs[:, inputs.shape[1]:], skip_special_tokens=True)[0]
        
        try:
            prediction = json.loads(prediction_text)
            valid_json_count += 1
            
            # Compare fields
            for key in ground_truth:
                total_fields += 1
                if key in prediction and str(prediction[key]).lower() == str(ground_truth[key]).lower():
                    correct_fields += 1
        except json.JSONDecodeError:
            total_fields += len(ground_truth) # All fields count as wrong if JSON is invalid

    print("\n--- Validation Results ---")
    print(f"Valid JSON Rate: {valid_json_count / len(test_data) * 100:.2f}%")
    print(f"Field-level Accuracy: {correct_fields / total_fields * 100:.2f}%")
    print("--------------------------")

if __name__ == "__main__":
    calculate_accuracy()
