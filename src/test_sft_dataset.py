import sys
import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoProcessor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset_sft import SFTDataset, sft_collate_fn

def test_sft_dataset():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vision_path = os.path.join(base_dir, "weights", "siglip-so400m-patch14-384")
    llm_path = os.path.join(base_dir, "weights", "Qwen2.5-0.5B")

    data_json = os.path.join(base_dir, "data", "coco", "llava_instruct_150k.json")
    image_dir = os.path.join(base_dir, "data", "coco", "train2017")

    print("Loading dataset...")
    tokenizer = AutoTokenizer.from_pretrained(llm_path, use_fast=False)
    processor = AutoProcessor.from_pretrained(vision_path)

    dataset = SFTDataset(
        data_path=data_json,
        image_dir=image_dir,
        processor=processor,
        tokenizer=tokenizer
    )

    print(f"✅ Dataset size: {len(dataset)}")

    item0 = dataset[0]
    print("\n==== Test 1 Item (Raw) ====")
    print(f"pixel_values shape: {item0['pixel_values'].shape}")  # 应该是 [3, 384, 384]
    print(f"input_ids shape:    {item0['input_ids'].shape}")     # 应该是 [S]
    print(f"labels shape:       {item0['labels'].shape}")        # 应该和 input_ids 一样长 [S]

    print("\n==== Test DataLoader (Batching & Padding) ====")
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        collate_fn=sft_collate_fn,
        shuffle=True
    )

    batch = next(iter(dataloader))
    pixel_values = batch['pixel_values']
    input_ids = batch['input_ids']
    labels = batch['labels']
    print(f"Batch pixel_values: {pixel_values.shape} (Expect: [2, 3, 384, 384])")
    print(f"Batch input_ids:    {input_ids.shape}    (Expect: [2, Max_Len])")
    print(f"Batch labels:       {labels.shape}       (Expect: [2, Max_Len])")

    print("\n Masking Check")
    print("-" * 60)

    sample_ids = input_ids[0]
    sample_labels = labels[0]

    decoded_str = ""

    for t, l in zip(sample_ids, sample_labels):
        token_str = tokenizer.decode([t])

        if l == -100:
            decoded_str += f"\033[91m{token_str}\033[0m"
        else:
            decoded_str += f"\033[92m{token_str}\033[0m"
    
    print(decoded_str)

if __name__ == "__main__":
    test_sft_dataset()