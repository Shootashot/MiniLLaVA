import torch
from transformers import AutoModel, AutoModelForCausalLM
import os

VISION_PATH = "./weights/siglip-so400m-patch14-384"
LLM_PATH = "./weights/Qwen2.5-0.5B"

def inspect_qwen():
    model = AutoModelForCausalLM.from_pretrained(LLM_PATH)
    config = model.config
    print(config)
    print(model)

def inspect_siglip():
    model = AutoModel.from_pretrained(VISION_PATH)
    config = model.config
    print(config)
    print(model)
    


if __name__ == "__main__":
    inspect_qwen()
    inspect_siglip()