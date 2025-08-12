# question_2_text_generator.py

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def generate_text_variations(prompt_text, num_variations=3):
    """
    Generates multiple text continuations from a given prompt.
    """
    inputs = tokenizer(prompt_text, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=100,
            temperature=0.7,
            do_sample=True,
            top_k=50,
            num_return_sequences=num_variations
        )
    
    # Decode all sequences and apply a robust cleaning process
    cleaned_texts = []
    for output in outputs:
        # Decode the raw text
        text = tokenizer.decode(output, skip_special_tokens=True)
        
        # Split text into lines, remove any empty lines, then join back together.
        # This removes blank lines from anywhere in the text.
        lines = [line for line in text.splitlines() if line.strip()]
        cleaned_text = "\n".join(lines)
        
        cleaned_texts.append(cleaned_text)
        
    return cleaned_texts

# --- Main Execution ---
model_name = "distilgpt2"
print(f"Initializing model from checkpoint: {model_name}")
try:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    print("\nInitialization complete.")
except Exception as e:
    print(f"\nFatal Error: {e}")
    exit()

user_prompt = input("\nEnter your starting prompt: ")
if not user_prompt:
    print("Prompt cannot be empty. Exiting.")
    exit()

print("\nGenerating text variations...")
generated_variations = generate_text_variations(user_prompt, num_variations=3)

output_filename = "generated_variations_output.txt"
print("\n--- Generated Variations ---")

try:
    with open(output_filename, "w", encoding="utf-8") as f:
        for i, text in enumerate(generated_variations):
            print(f"\n--- Variation {i+1} ---\n{text}")
            f.write(f"--- Variation {i+1} ---\n")
            f.write(f"{text}\n\n")
            
    print(f"\nSuccessfully saved {len(generated_variations)} variations to '{output_filename}'")
except IOError as e:
    print(f"\nError: Could not save file. {e}")