import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import pickle

model_id = "LiquidAI/LFM2.5-350M"
model = AutoModelForCausalLM.from_pretrained(model_id, dtype='bfloat16')
tokenizer = AutoTokenizer.from_pretrained(model_id)
path = os.path.dirname(os.getcwd()) + '/models'
os.makedirs(path, exist_ok=True)
model.save_pretrained(path)
tokenizer.save_pretrained(path)
