from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-2.8b")
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-2.8b")
model.save_pretrained("./pythia-2.8b")
tokenizer.save_pretrained("./pythia-2.8b")