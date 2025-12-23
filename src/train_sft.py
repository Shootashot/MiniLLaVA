import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from transformers import AutoProcessor, AutoTokenizer
from tqdm import tqdm
from peft import LoraConfig, get_peft_model, TaskType

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.modeling_minillava import MiniLLaVAModel
from data.dataset_sft import SFTDataset, sft_collate_fn

class Config:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    VISION_PATH = os.path.join(BASE_DIR, "weights", "siglip-so400m-patch14-384")
    LLAVA_PATH = os.path.join(BASE_DIR, "weights", "Qwen2.5-0.5B")

    PROJECTOR_PATH = os.path.join(BASE_DIR, "output", "projector_epoch_1.pt")

    DATA_JSON = os.path.join(BASE_DIR, "data", "coco", "llava_instruct_150k.json")
    IMAGE_DIR = os.path.join(BASE_DIR, "data", "coco", "train2017")

    OUTPUT_DIR = os.path.join(BASE_DIR, "output")

    BATCH_SIZE = 2
    GRAD_ACCUMULATION = 8

    LR = 2e-4
    EPOCHS = 1
    MAX_LENGTH = 1536

def train():
    if not os.path.exists(Config.OUTPUT_DIR):
        os.makedirs(Config.OUTPUT_DIR)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Starting SFT Training on {device}...")

    print("Loading Model Components...")
    model = MiniLLaVAModel(Config.VISION_PATH, Config.LLAVA_PATH)

    print(f"💿 Loading Stage 1 Projector from: {Config.PROJECTOR_PATH}")
    projector_state_dict = torch.load(Config.PROJECTOR_PATH, map_location=device)
    model.projector.load_state_dict(projector_state_dict)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model.llm = get_peft_model(model.llm, lora_config)

    # 5. 设置训练策略 (冻结与解冻)
    # LLaVA 论文的标准做法：
    # Vision Tower: 冻结 (不练)
    # Projector:    解冻 (继续练)
    # LLM:          LoRA (练新增的参数)

    for param in model.vision_tower.parameters():
        param.requires_grad = False
    
    for param in model.projector.parameters():
        param.requires_grad = True
    
    model.llm.print_trainable_parameters()
    print(f"Projector is trainable: {all(p.requires_grad for p in model.projector.parameters())}")

    model.to(device)

    print("Loading Dataset...")
    processor = AutoProcessor.from_pretrained(Config.VISION_PATH)
    tokenizer = AutoTokenizer.from_pretrained(Config.LLAVA_PATH)

    dataset = SFTDataset(
        Config.DATA_JSON, 
        Config.IMAGE_DIR, 
        processor, 
        tokenizer,
        max_length=Config.MAX_LENGTH
    )

    dataloader = DataLoader(
        dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        collate_fn=sft_collate_fn,
        num_workers=4,
        pin_memory=True
    )

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=Config.LR)
    scaler = GradScaler()

    print("🔥 Start SFT Training...")
    model.train()

    global_step = 0
    total_loss = 0
    progress_bar = tqdm(dataloader, desc="SFT Training")

    NUM_PATCHES = 729

    for step, batch in enumerate(progress_bar):
        if batch is None: continue

        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        text_labels = batch["labels"].to(device)

        image_labels = torch.full(
            (input_ids.shape[0], NUM_PATCHES),
            -100,
            device=device,
            dtype=torch.long
        )

        labels = torch.cat([image_labels, text_labels], dim=1)        

        with autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss / Config.GRAD_ACCUMULATION

        scaler.scale(loss).backward()
        total_loss += loss.item() * Config.GRAD_ACCUMULATION

        if (step + 1) % Config.GRAD_ACCUMULATION == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            global_step += 1
        
            progress_bar.set_postfix({"loss": f"{total_loss / (step+1):.4f}", "step": global_step})
        
        if global_step > 0 and global_step % 500 == 0 and (step + 1) % Config.GRAD_ACCUMULATION == 0:
            save_path = os.path.join(Config.OUTPUT_DIR, f"sft_checkpoint_step_{global_step}")
            os.makedirs(save_path, exist_ok=True)
            
            model.llm.save_pretrained(save_path)
            torch.save(model.projector.state_dict(), os.path.join(save_path, "projector.pt"))
            print(f"Saved checkpoint to {save_path}")

    print("🎉 Training Finished! Saving final weights...")
    final_path = os.path.join(Config.OUTPUT_DIR, "sft_final_model")
    os.makedirs(final_path, exist_ok=True)

    model.llm.save_pretrained(final_path)
    torch.save(model.projector.state_dict(), os.path.join(final_path, "projector.pt"))

    print(f"Saved all weights to {final_path}")

if __name__ == "__main__":
    train()
