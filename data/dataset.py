import os
import json
from torch.utils.data import Dataset
import torch
from PIL import Image
from transformers import AutoTokenizer, AutoProcessor

class MiniLLaVADataset(Dataset):
    def __init__(self, data_path, image_dir, vision_model_path, llm_model_path):
        """
        __init__ 的 Docstring
    
        :param self: 说明
        :param data_path: 包含caption的json文件路径
        :param image_dir: 图片所在目录路径
        :param vision_model_path: 用来加载Processor (vision)
        :param llm_model_path: 用来加载Tokenizer (text)
        """
        self.data = json.load(open(data_path, 'r', encoding='utf-8'))
        self.image_dir = image_dir

        # 1. 加载Processor (vision)
        print(f"loading vision processor from {vision_model_path}...")
        self.processor = AutoProcessor.from_pretrained(vision_model_path)

        # 2. 加载Tokenizer (text)
        print(f"loading text tokenizer from {llm_model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_path)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        item = self.data[idx]

        # 1. 处理图片
        image_file = item['image']
        image_path = os.path.join(self.image_dir, image_file)

        # 2. convert image to RGB
        image = Image.open(image_path).convert("RGB")

        # 3. 使用processor处理图片
        # 去除batch维度[1, 3, H, W] -> [3, H, W]
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.squeeze(0)

        # 4. 处理文本
        text = item['text']
        
        input_ids = self.tokenizer(
            text,
            return_tensors="pt"
        ).input_ids.squeeze(0)  # 去除batch维度 [1, S] -> [S]

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids
        }
    
def collate_fn(batch):
    """
    collate_fn 的 Docstring
    整理批次,因为文本长度不一，DataLoader 没法直接 stack，必须用这个函数来做 Padding
    :param batch: 说明
    """
    pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
    input_ids_list = [item["input_ids"] for item in batch]
    input_ids_padded = torch.nn.utils.rnn.pad_sequence(
        input_ids_list,
        batch_first=True,
        padding_value=151643
    )

    attention_mask = (input_ids_padded != 151643).long()

    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids_padded,
        "attention_mask": attention_mask
    }
