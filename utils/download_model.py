import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import pickle

model_id = "Qwen/Qwen3-0.6B"
model = AutoModelForCausalLM.from_pretrained(model_id, dtype='bfloat16')
tokenizer = AutoTokenizer.from_pretrained(model_id)
path = os.path.dirname(os.getcwd()) + '/models'
# os.removedirs(path)
os.makedirs(path, exist_ok=True)
model.save_pretrained(path)
tokenizer.save_pretrained(path)
