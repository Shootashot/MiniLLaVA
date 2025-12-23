import json
import os
import random

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COCO_ROOT = os.path.join(BASE_DIR, "data", "coco")

ANNOTATION_FILE = os.path.join(COCO_ROOT, "annotations", "captions_val2017.json")
OUTPUT_FILE = os.path.join(COCO_ROOT, "mini_llava_data.json")

def convert_data():
    if not os.path.exists(ANNOTATION_FILE):
        print(f"Annotation file not found: {ANNOTATION_FILE}")
        return
    
    print(f"正在读取 COCO 标注文件: {ANNOTATION_FILE}")
    with open(ANNOTATION_FILE, 'r') as f:
        coco_data = json.load(f)
    
    # COCO 结构
    # "images": [{"id": 123, "file_name": "xxx.jpg"}, ...]
    # "annotations": [{"image_id": 123, "caption": "A caption."}, ...]

    # 1. 创建 image_id 到 file_name 的映射
    print("创建 image_id 到 file_name 的映射...")
    id_to_filename = {}
    for img in coco_data['images']:
        id_to_filename[img['id']] = img['file_name']
    
    # 2. 提取并转换
    print("提取并转换数据...")
    llava_data = []

    for anno in coco_data['annotations']:
        image_id = anno['image_id']
        caption = anno['caption']
        file_name = id_to_filename.get(image_id, None)
        
        if file_name is not None:
            llava_data.append(
                {
                    "image": file_name,
                    "text": caption
                }
            )
    
    random.shuffle(llava_data)

    print(f"转换完成，共处理 {len(llava_data)} 条数据。")
    print(f"示例数据: {llava_data[0]}")

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(llava_data, f, indent=2)
    print(f"转换后的数据已保存到: {OUTPUT_FILE}")

if __name__ == "__main__":
    convert_data()
