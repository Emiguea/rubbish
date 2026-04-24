import os
import platform
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torch

from train_config import train_config, get_device as config_get_device, get_num_workers

class GarbageDataset(Dataset):
    def __init__(self, data_dir, transform=None, class_mapping=None):
        self.data_dir = data_dir
        self.transform = transform
        self.class_mapping = class_mapping or train_config.CLASS_TO_IDX
        
        self.image_paths = []
        self.labels = []
        self.found_classes = set()
        
        self._load_dataset()
    
    def _get_class_idx(self, folder_name):
        folder_lower = folder_name.lower()
        folder_stripped = folder_name.strip()
        
        if folder_name in self.class_mapping:
            return self.class_mapping[folder_name]
        if folder_stripped in self.class_mapping:
            return self.class_mapping[folder_stripped]
        if folder_lower in self.class_mapping:
            return self.class_mapping[folder_lower]
        
        try:
            idx = int(folder_name)
            if idx in self.class_mapping:
                return self.class_mapping[idx]
        except ValueError:
            pass
        
        return None
    
    def _load_dataset(self):
        if not os.path.exists(self.data_dir):
            print(f"Warning: Directory not found: {self.data_dir}")
            return
        
        items = os.listdir(self.data_dir)
        folders = [item for item in items 
                  if os.path.isdir(os.path.join(self.data_dir, item))]
        
        if not folders:
            print(f"Warning: No subdirectories found in {self.data_dir}")
            print(f"Expected structure: {self.data_dir}/[class_name]/images.jpg")
            return
        
        for folder_name in folders:
            class_idx = self._get_class_idx(folder_name)
            
            if class_idx is not None:
                class_dir = os.path.join(self.data_dir, folder_name)
                class_name = train_config.IDX_TO_CLASS.get(class_idx, folder_name)
                self.found_classes.add(class_idx)
                
                img_count = 0
                for img_file in os.listdir(class_dir):
                    if self._is_image_file(img_file):
                        self.image_paths.append(os.path.join(class_dir, img_file))
                        self.labels.append(class_idx)
                        img_count += 1
                
                print(f"  Found class '{class_name}' (idx={class_idx}): {img_count} images in folder '{folder_name}'")
            else:
                print(f"  Warning: Unrecognized folder '{folder_name}' - skipping")
                print(f"    Expected folder names: {list(train_config.CLASS_TO_IDX.keys())[:20]}...")
        
        print(f"\nLoaded {len(self.image_paths)} images from {self.data_dir}")
        
        for idx in sorted(train_config.IDX_TO_CLASS.keys()):
            class_name = train_config.IDX_TO_CLASS[idx]
            count = self.labels.count(idx)
            status = "✓" if idx in self.found_classes else "✗"
            print(f"  {status} {class_name}: {count} images")
        
        missing_classes = set(train_config.IDX_TO_CLASS.keys()) - self.found_classes
        if missing_classes:
            print(f"\nWarning: Missing classes: {[train_config.IDX_TO_CLASS[idx] for idx in missing_classes]}")
    
    def _is_image_file(self, filename):
        valid_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}
        return os.path.splitext(filename.lower())[1] in valid_extensions
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new('RGB', (224, 224), (128, 128, 128))
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_data_transforms():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(train_config.MODEL_CONFIG['image_size']),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=train_config.DATA_TRANSFORMS['train']['normalize']['mean'],
            std=train_config.DATA_TRANSFORMS['train']['normalize']['std']
        )
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(train_config.MODEL_CONFIG['image_size']),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=train_config.DATA_TRANSFORMS['val']['normalize']['mean'],
            std=train_config.DATA_TRANSFORMS['val']['normalize']['std']
        )
    ])
    
    return {
        'train': train_transform,
        'val': val_transform,
        'test': val_transform
    }

def get_data_loaders(batch_size=None, num_workers=None):
    batch_size = batch_size or train_config.MODEL_CONFIG['batch_size']
    
    if num_workers is None:
        num_workers = get_num_workers() if platform.system() != 'Windows' else 0
    
    print(f"\nData Loader Configuration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Num workers: {num_workers}")
    print()
    
    transforms = get_data_transforms()
    
    image_datasets = {}
    dataloaders = {}
    
    for phase in ['train', 'val', 'test']:
        data_dir = getattr(train_config, f'{phase.upper()}_DIR')
        
        print(f"\nLoading {phase} dataset from: {data_dir}")
        print("-" * 60)
        
        if os.path.exists(data_dir):
            image_datasets[phase] = GarbageDataset(
                data_dir,
                transform=transforms[phase]
            )
            
            if len(image_datasets[phase]) > 0:
                shuffle = (phase == 'train')
                dataloaders[phase] = DataLoader(
                    image_datasets[phase],
                    batch_size=batch_size,
                    shuffle=shuffle,
                    num_workers=num_workers,
                    pin_memory=torch.cuda.is_available()
                )
            else:
                print(f"Warning: No images found in {data_dir}")
        else:
            print(f"Warning: Directory not found: {data_dir}")
    
    return dataloaders, image_datasets

def get_class_names():
    return train_config.CLASS_NAMES

def get_device():
    return torch.device(config_get_device())

if __name__ == '__main__':
    print("=" * 60)
    print("Testing Data Module")
    print("=" * 60)
    
    from train_config import create_directories
    create_directories()
    
    print("\n" + "=" * 60)
    print("Class Mapping Configuration")
    print("=" * 60)
    print("\nSupported folder names for each class:")
    for idx, class_name in train_config.IDX_TO_CLASS.items():
        aliases = [k for k, v in train_config.CLASS_TO_IDX.items() if v == idx and k != idx and k != class_name]
        print(f"\n  {idx}: {class_name}")
        if aliases:
            print(f"     Aliases: {aliases[:10]}...")
    
    print("\n" + "=" * 60)
    print("Device Configuration")
    print("=" * 60)
    device = get_device()
    print(f"Device: {device}")
    
    print("\n" + "=" * 60)
    print("Worker Configuration")
    print("=" * 60)
    print(f"Platform: {platform.system()}")
    if platform.system() == 'Windows':
        print(f"NUM_WORKERS: 0 (Windows requires num_workers=0 for DataLoader)")
    else:
        print(f"NUM_WORKERS: {train_config.NUM_WORKERS}")
    
    print("\n" + "=" * 60)
