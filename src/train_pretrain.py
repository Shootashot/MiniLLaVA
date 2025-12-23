import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from tqdm import tqdm
import math

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.modeling_minillava import MiniLLaVAModel
from data.dataset import MiniLLaVADataset, collate_fn

class Config:
    BATCH_SIZE = 1
    GRAD_ACCUMULATION = 8

    LR = 1e-3
    EPOCHS = 1

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    VISION_PATH = os.path.join(BASE_DIR, "weights", "siglip-so400m-patch14-384")
    LLAVA_PATH = os.path.join(BASE_DIR, "weights", "Qwen2.5-0.5B")

    DATA_JSON = os.path.join(BASE_DIR, "data", "coco", "mini_llava_data.json")
    IMAGE_DIR = os.path.join(BASE_DIR, "data", "coco", "val2017")

    OUTPUT_DIR = os.path.join(BASE_DIR, "output")

def train():
    if not os.path.exists(Config.OUTPUT_DIR):
        os.makedirs(Config.OUTPUT_DIR)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")

    print("Loading model...")
    model = MiniLLaVAModel(Config.VISION_PATH, Config.LLAVA_PATH)
    model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params} / {total_params} ({100 * trainable_params / total_params:.2f}%)")

    print("Loading dataset...")
    dataset = MiniLLaVADataset(
        Config.DATA_JSON, 
        Config.IMAGE_DIR,
        Config.VISION_PATH,
        Config.LLAVA_PATH
    )
    dataloader = DataLoader(
        dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True
    )

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=Config.LR)
    scaler = GradScaler("cuda")

    print("Starting training...")
    model.train()

    NUM_PATCHES = 729

    for epoch in range(Config.EPOCHS):
        total_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{Config.EPOCHS}")

        for step, batch in enumerate(progress_bar):
            pixel_values = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch["attention_mask"].to(device)

            image_labels = torch.full(
                (input_ids.shape[0], NUM_PATCHES),
                -100,
                device=device,
                dtype=torch.long
            )

            text_labels = input_ids.clone()
            text_labels[attention_mask == 0] = -100

            labels = torch.cat([image_labels, text_labels], dim=1)

            with autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss / Config.GRAD_ACCUMULATION
            
            scaler.scale(loss).backward()

            if (step + 1) % Config.GRAD_ACCUMULATION == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            current_loss = loss.item() * Config.GRAD_ACCUMULATION
            total_loss += current_loss
            progress_bar.set_postfix({"loss": f"{current_loss:.4f}"})
    
    avg_loss = total_loss / len(dataloader)
    print(f"\nEpoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")

    save_path = os.path.join(Config.OUTPUT_DIR, f"projector_epoch_{epoch+1}.pt")
    torch.save(model.projector.state_dict(), save_path)
    print(f"Model projector saved to: {save_path}")

if __name__ == "__main__":
    train()





