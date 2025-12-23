import json
import os
import torch
from torch.utils.data import Dataset
from PIL import Image

class SFTDataset(Dataset):
    def __init__(self, data_path, image_dir, processor, tokenizer, max_length=2048):
        """
        :param data_path: llava_instruct_150k.json 的路径
        :param image_dir: train2017 图片文件夹的路径
        :param max_length: 防止对话太长，默认截断到2048 
        """
        print(f"Loading data from {data_path}...")
        self.data = json.load(open(data_path, "r"))
        self.image_dir = image_dir

        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length

        # "定义 Qwen 的特殊标记"
        self.im_start = "<|im_start|>"
        self.im_end = "<|im_end|>"
        self.ignore_index = -100

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # 1. 获取一条数据
        item = self.data[idx]

        # 2. 读取并处理图片
        image_file = item["image"]
        image_path = os.path.join(self.image_dir, image_file)

        try:
            image = Image.open(image_path).convert("RGB")
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}, skipping...")
            return self.__getitem__((idx + 1) % len(self.data))
        
        # 3. 处理多轮对话
        conversations = item["conversations"]

        input_ids = []
        labels = []

        # 3.1添加 System Prompt
        system_text = f"{self.im_start}system\nYou are a helpful assistant.{self.im_end}\n"
        system_ids = self.tokenizer.encode(system_text, add_special_tokens=False)
        input_ids += system_ids
        labels += [self.ignore_index] * len(system_ids)

        # 3.2 循环多轮对话
        for turn in conversations:
            role = turn["from"] # "human" or "gpt"
            content = turn["value"]

            if role == "human":
                role_str = "user"
            else:
                role_str = "assistant"
            
            # 构造这一句话的文本
            text_chunk = f"{self.im_start}{role_str}\n{content}{self.im_end}\n"

            chunk_ids = self.tokenizer.encode(text_chunk, add_special_tokens=False)

            input_ids += chunk_ids

            if role == "human":
                labels += [self.ignore_index] * len(chunk_ids)
            else:
                labels += chunk_ids
        
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            labels = labels[:self.max_length]

        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long)

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "labels": labels
        }

def sft_collate_fn(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return 0
    
    pixel_values = torch.stack([x["pixel_values"] for x in batch], dim=0)

    input_ids_list = [x["input_ids"] for x in batch]
    labels_list = [x["labels"] for x in batch]

    input_ids_padded = torch.nn.utils.rnn.pad_sequence(
        input_ids_list,
        batch_first=True,
        padding_value=151643
    )

    labels_padded = torch.nn.utils.rnn.pad_sequence(
        labels_list,
        batch_first=True,
        padding_value=-100
    )

    attention_mask = (input_ids_padded != 151643).long()

    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids_padded,
        "labels": labels_padded,
        "attention_mask": attention_mask
    }
