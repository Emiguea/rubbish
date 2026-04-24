import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from train_config import train_config, create_directories

CLASS_COLORS = {
    '可回收物': {
        'background': [(200, 230, 200), (180, 220, 180), (220, 240, 220)],
        'shapes': ['circle', 'triangle', 'square'],
        'colors': [(0, 150, 0), (0, 180, 0), (50, 150, 50)]
    },
    '有害垃圾': {
        'background': [(230, 200, 200), (255, 220, 220), (240, 210, 210)],
        'shapes': ['circle', 'triangle', 'cross'],
        'colors': [(200, 0, 0), (180, 0, 0), (220, 50, 50)]
    },
    '厨余垃圾': {
        'background': [(210, 180, 140), (200, 170, 130), (190, 160, 120)],
        'shapes': ['circle', 'irregular', 'splat'],
        'colors': [(139, 69, 19), (160, 82, 45), (101, 67, 33)]
    },
    '其他垃圾': {
        'background': [(180, 180, 180), (190, 190, 190), (170, 170, 170)],
        'shapes': ['rectangle', 'mixed', 'dots'],
        'colors': [(100, 100, 100), (80, 80, 80), (120, 120, 120)]
    }
}

def generate_synthetic_image(class_name, image_size=224):
    class_info = CLASS_COLORS.get(class_name, CLASS_COLORS['其他垃圾'])
    
    bg_color = random.choice(class_info['background'])
    shape_type = random.choice(class_info['shapes'])
    shape_color = random.choice(class_info['colors'])
    
    image = Image.new('RGB', (image_size, image_size), bg_color)
    draw = ImageDraw.Draw(image)
    
    num_shapes = random.randint(3, 8)
    
    for _ in range(num_shapes):
        x = random.randint(20, image_size - 40)
        y = random.randint(20, image_size - 40)
        size = random.randint(20, 60)
        
        variation = random.randint(-30, 30)
        color = tuple(max(0, min(255, c + variation)) for c in shape_color)
        
        if shape_type == 'circle':
            draw.ellipse([x, y, x + size, y + size], fill=color, outline=None)
        elif shape_type == 'triangle':
            points = [
                (x + size // 2, y),
                (x, y + size),
                (x + size, y + size)
            ]
            draw.polygon(points, fill=color, outline=None)
        elif shape_type == 'square' or shape_type == 'rectangle':
            w = random.randint(int(size * 0.7), size)
            h = random.randint(int(size * 0.7), size)
            draw.rectangle([x, y, x + w, y + h], fill=color, outline=None)
        elif shape_type == 'cross':
            line_width = size // 4
            draw.rectangle([x, y + size // 2 - line_width // 2, 
                           x + size, y + size // 2 + line_width // 2], 
                          fill=color)
            draw.rectangle([x + size // 2 - line_width // 2, y,
                           x + size // 2 + line_width // 2, y + size],
                          fill=color)
        elif shape_type == 'splat':
            for _ in range(random.randint(5, 10)):
                sx = x + random.randint(0, size // 2)
                sy = y + random.randint(0, size // 2)
                s = random.randint(size // 4, size // 2)
                draw.ellipse([sx, sy, sx + s, sy + s], fill=color)
        elif shape_type == 'dots':
            for _ in range(random.randint(10, 20)):
                dx = x + random.randint(0, size)
                dy = y + random.randint(0, size)
                d = random.randint(5, 15)
                draw.ellipse([dx, dy, dx + d, dy + d], fill=color)
        elif shape_type == 'irregular':
            points = []
            num_points = random.randint(5, 8)
            for _ in range(num_points):
                points.append((x + random.randint(0, size), y + random.randint(0, size)))
            draw.polygon(points, fill=color)
        elif shape_type == 'mixed':
            draw.rectangle([x, y, x + size // 2, y + size], fill=color)
            draw.ellipse([x + size // 3, y, x + size, y + size], fill=color)
    
    noise_amount = random.randint(5, 15)
    for _ in range(noise_amount):
        nx = random.randint(0, image_size - 1)
        ny = random.randint(0, image_size - 1)
        noise_color = tuple(random.randint(0, 255) for _ in range(3))
        draw.point((nx, ny), fill=noise_color)
    
    return image

def generate_dataset(num_train=100, num_val=20, num_test=20):
    print("=" * 60)
    print("Generating Synthetic Dataset")
    print("=" * 60)
    print()
    
    create_directories()
    
    splits = {
        'train': num_train,
        'val': num_val,
        'test': num_test
    }
    
    for split_name, num_per_class in splits.items():
        split_dir = getattr(train_config, f'{split_name.upper()}_DIR')
        
        print(f"\nGenerating {split_name} set ({num_per_class} images per class)...")
        
        for class_name in train_config.CLASS_NAMES:
            class_dir = os.path.join(split_dir, class_name)
            
            if not os.path.exists(class_dir):
                os.makedirs(class_dir)
            
            for i in range(num_per_class):
                image = generate_synthetic_image(class_name)
                
                filename = f"{class_name}_{i + 1:04d}.png"
                filepath = os.path.join(class_dir, filename)
                
                image.save(filepath)
                
                if (i + 1) % 20 == 0:
                    print(f"  {class_name}: {i + 1}/{num_per_class}")
    
    print("\n" + "=" * 60)
    print("Dataset Generation Complete!")
    print("=" * 60)
    print()
    print(f"Data directory: {train_config.DATA_DIR}")
    print()
    print("Dataset structure:")
    for split_name in ['train', 'val', 'test']:
        print(f"\n  {split_name}/")
        for class_name in train_config.CLASS_NAMES:
            class_dir = os.path.join(
                getattr(train_config, f'{split_name.upper()}_DIR'),
                class_name
            )
            if os.path.exists(class_dir):
                count = len([f for f in os.listdir(class_dir) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                print(f"    ├── {class_name}/ ({count} images)")
    
    print()
    print("Next steps:")
    print("1. Run 'python train.py' to train the model")
    print("2. Or replace the synthetic data with your real dataset")

def download_garbage_dataset():
    print("=" * 60)
    print("Downloading Real Garbage Dataset")
    print("=" * 60)
    print()
    print("Recommended datasets:")
    print()
    print("1. Kaggle - Garbage Classification Dataset")
    print("   URL: https://www.kaggle.com/asdasdasasdas/garbage-classification")
    print("   - 6 classes: cardboard, glass, metal, paper, plastic, trash")
    print("   - ~2500 images")
    print()
    print("2. Kaggle - TrashNet Dataset")
    print("   URL: https://www.kaggle.com/dataset/mostafabahri/trashnet")
    print("   - Same as above, original dataset")
    print()
    print("3. HuggingFace Datasets")
    print("   - Search for 'garbage' or 'trash' datasets")
    print()
    print("How to use:")
    print("1. Download one of the datasets above")
    print("2. Organize into 4 folders: 可回收物, 有害垃圾, 厨余垃圾, 其他垃圾")
    print("   - 可回收物: cardboard, glass, metal, paper, plastic")
    print("   - 有害垃圾: batteries, electronics, chemicals")
    print("   - 厨余垃圾: food, organic")
    print("   - 其他垃圾: trash, contaminated items")
    print("3. Place in data/train/, data/val/, data/test/")
    print("4. Run 'python train.py'")
    print()
    
    try:
        from datasets import load_dataset
        print("Attempting to download sample dataset from HuggingFace...")
        print("(This may take a while)")
        
        dataset = load_dataset("garbage-classification", split="train[:100]", trust_remote_code=True)
        print(f"Downloaded {len(dataset)} samples")
        
        for idx, sample in enumerate(dataset):
            image = sample['image']
            label = sample['label']
            class_name = dataset.features['label'].int2str(label)
            
            save_dir = os.path.join(train_config.TRAIN_DIR, class_name)
            os.makedirs(save_dir, exist_ok=True)
            
            image.save(os.path.join(save_dir, f"sample_{idx:04d}.jpg"))
        
        print("Sample dataset downloaded!")
    except Exception as e:
        print(f"Could not download automatically: {e}")
        print("\nPlease download manually using the links above.")

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'download':
        download_garbage_dataset()
    else:
        generate_dataset(
            num_train=200,
            num_val=40,
            num_test=40
        )
