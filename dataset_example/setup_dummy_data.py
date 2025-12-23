import os
import json
from PIL import Image

# 1. 定义路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset_example")

def create_dummy_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    # 生成标准的 JPG 图片 (384x384 红色)
    image_path = os.path.join(DATA_DIR, "test_image.jpg")
    img = Image.new('RGB', (384, 384), color='red')
    img.save(image_path)
    print(f"✅ 生成合法图片: {image_path}")
    
    # 生成匹配的 JSON
    json_path = os.path.join(DATA_DIR, "data.json")
    dummy_data = [
        {"image": "test_image.jpg", "text": "This is a red image."},
        {"image": "test_image.jpg", "text": "Testing padding functionality."}
    ]
    with open(json_path, "w") as f:
        json.dump(dummy_data, f)

if __name__ == "__main__":
    create_dummy_data()

