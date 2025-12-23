import torch
import os
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
from peft import PeftModel

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.modeling_minillava import MiniLLaVAModel

def inference(image_path, prompt, model_path="./output/projector_epoch_1.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Inference on: {device}")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vision_path = os.path.join(base_dir, "weights", "siglip-so400m-patch14-384")
    llm_path = os.path.join(base_dir, "weights", "Qwen2.5-0.5B")

    print("Loading MiniLLaVA...")
    model = MiniLLaVAModel(vision_path, llm_path)

    print(f"Loading Trained Projector: {model_path}")
    projector_state_dict = torch.load(model_path, map_location=device)
    model.projector.load_state_dict(projector_state_dict)

    model.projector.to(dtype=torch.float16)

    model.to(device)
    model.eval()

    processor = AutoProcessor.from_pretrained(vision_path)
    tokenizer = AutoTokenizer.from_pretrained(llm_path)

    print(f"Processing Image: {image_path}")
    raw_image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=raw_image, return_tensors="pt").pixel_values.to(device, dtype=torch.float16)

    with torch.no_grad():
        image_embeds = model.vision_tower(pixel_values).last_hidden_state
        image_embeds = model.projector(image_embeds)

        text_only = f"User: \n{prompt}\nAssistant:"
        text_input_ids = tokenizer(text_only, return_tensors="pt").input_ids.to(device)
        text_embeds = model.llm.model.embed_tokens(text_input_ids)

        inputs_embeds = torch.cat([image_embeds, text_embeds], dim=1)

        print("Generating response...")
        outputs = model.llm.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("-" * 30)
        print(f"💬 Response: {response}")
        print("-" * 30)

def inference_sft(image_path, prompt, model_path='./output/sft_final_model'):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Inference on: {device}")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vision_path = os.path.join(base_dir, "weights", "siglip-so400m-patch14-384")
    llm_path = os.path.join(base_dir, "weights", "Qwen2.5-0.5B")

    print("Loading Base Models...")
    model = MiniLLaVAModel(vision_path, llm_path)

    projector_path = os.path.join(model_path, "projector.pt")
    print(f"Loading Trained Projector: {projector_path}")

    if os.path.exists(projector_path):
        projector_state_dict = torch.load(projector_path, map_location=device)
        model.projector.load_state_dict(projector_state_dict)
    else:
        print(f"⚠️ Warning: Projector not found at {projector_path}")
    
    print(f"Loading LoRA Adapter from: {model_path}")
    model.llm = PeftModel.from_pretrained(model.llm, model_path)

    model.projector.to(dtype=torch.float16)
    model.to(device)
    model.eval()

    processor = AutoProcessor.from_pretrained(vision_path)
    tokenizer = AutoTokenizer.from_pretrained(llm_path)

    print(f"Processing Image: {image_path}")
    raw_image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=raw_image, return_tensors="pt").pixel_values.to(device, dtype=torch.float16)

    with torch.no_grad():
        image_embeds = model.vision_tower(pixel_values).last_hidden_state
        image_embeds = model.projector(image_embeds)
    
        text_only = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n"
            f"{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        text_input_ids = tokenizer(text_only, return_tensors="pt").input_ids.to(device)

        text_embeds = model.llm.get_input_embeddings()(text_input_ids)

        inputs_embeds = torch.cat([image_embeds, text_embeds], dim=1)

        print("Generating response...")
        outputs = model.llm.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("-" * 30)
        print(f"💬 Response: {response}")
        print("-" * 30)

if __name__ == "__main__":
    test_image = "./data/coco/val2017/000000000285.jpg"

    sft_model_dir = "./output/sft_final_model"

    if not os.path.exists(test_image):
        print(f"⚠️ Image not found: {test_image}")
        print("Please verify the image path in the script!")
    else:
        # prompt = "Describe this image briefly."
        prompt = "Describe this image."
        # inference(test_image, prompt)
        inference_sft(test_image, prompt, sft_model_dir)
