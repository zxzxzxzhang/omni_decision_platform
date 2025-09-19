#pythia-2.8b
## Read local model and conduct dialogue
# Place in the pythia-2.8b model folder in the same directory as this script

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(".")
model = AutoModelForCausalLM.from_pretrained(".", torch_dtype=torch.float32)

# Conduct dialogue
while True:
    prompt = input("You: ")
    if prompt.strip().lower() in ["exit", "quit"]:
        break
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.7)
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print("pythia-2.8b: " + response)