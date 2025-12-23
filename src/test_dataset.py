import sys
import os
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import MiniLLaVADataset, collate_fn

def test_dataset():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vision_path = os.path.join(base_dir, "weights", "siglip-so400m-patch14-384")
    llm_path = os.path.join(base_dir, "weights", "Qwen2.5-0.5B")

    data_json = os.path.join(base_dir, "dataset_example", "data.json")
    image_dir = os.path.join(base_dir, "dataset_example")

    print("Loading dataset...")
    dataset = MiniLLaVADataset(
        data_path=data_json,
        image_dir=image_dir,
        vision_model_path=vision_path,
        llm_model_path=llm_path
    )
    print(f"Dataset size: {len(dataset)}")

    item0 = dataset[0]
    print("==== test 1 item ====")
    print(f"pixel_values shape: {item0['pixel_values'].shape}")  # 应该是 [3, H, W]
    print(f"input_ids shape: {item0['input_ids'].shape}")        # 应该是 [S]

    # 测试 DataLoader 和 collate_fn
    print("Testing DataLoader with collate_fn...")
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        collate_fn=collate_fn
    )

    batch = next(iter(dataloader))

    print("==== test 1 batch ====")
    print(f"batch pixel_values shape: {batch['pixel_values'].shape}")  # 应该是 [2, 3, H, W]

    print(f"batch input_ids shape: {batch['input_ids'].shape}")        # 应该是 [2, S_max]

    print(f"batch attention_mask shape: {batch['attention_mask'].shape}")  # 应该是 [2, S_max]

    print("\n查看 Mask内容:")
    print(batch['attention_mask'])

if __name__ == "__main__":
    test_dataset()
