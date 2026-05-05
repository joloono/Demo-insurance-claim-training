import json
import random

SYSTEM_PROMPT = "Du bist ein präziser Extraktions-Assistent. Antworte ausschließlich in validem JSON gemäß diesem Schema: {schaden_kategorie, datum, ort, kurzbeschreibung, verletzungen_vorhanden, policennummer}."

def prepare_quality_data(input_file="testdatasets.json", train_file="dataset_train.jsonl", eval_file="dataset_eval.jsonl", split_ratio=0.8):
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        raw_data = [json.loads(line) for line in lines]
        
        # Add system prompt for better steering if not present
        processed_data = []
        for entry in raw_data:
            messages = entry["messages"]
            # If no system prompt, insert one at the beginning
            if messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
            processed_data.append({"messages": messages})

        random.shuffle(processed_data)
        
        split_point = int(len(processed_data) * split_ratio)
        train_data = processed_data[:split_point]
        eval_data = processed_data[split_point:]
        
        with open(train_file, "w", encoding="utf-8") as f:
            for entry in train_data:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                
        with open(eval_file, "w", encoding="utf-8") as f:
            for entry in eval_data:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        
        print(f"Prepared {len(train_data)} training and {len(eval_data)} eval examples with System Prompts.")
        
    except FileNotFoundError:
        print(f"Error: {input_file} not found.")

if __name__ == "__main__":
    prepare_quality_data()
