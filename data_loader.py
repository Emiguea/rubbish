import os
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torch

from train_config import train_config

class GarbageDataset(Dataset):
    def __init__(self, data_dir, transform=None, class_mapping=None):
        self.data_dir = data_dir
        self.transform = transform
        self.class_mapping = class_mapping or self._get_default_class_mapping()
        self.reverse_mapping = {v: k for k, v in self.class_mapping.items()}
        
        self.image_paths = []
        self.labels = []
        self._load_dataset()
    
    def _get_default_class_mapping(self):
        mapping = {}
        for idx, class_name in enumerate(train_config.CLASS_NAMES):
            mapping[class_name] = idx
        return mapping
    
    def _load_dataset(self):
        for class_name in train_config.CLASS_NAMES:
            class_dir = os.path.join(self.data_dir, class_name)
            
            if not os.path.exists(class_dir):
                alt_names = train_config.CLASS_FOLDERS.get(class_name, [])
                for alt_name in alt_names:
                    alt_dir = os.path.join(self.data_dir, alt_name)
                    if os.path.exists(alt_dir):
                        class_dir = alt_dir
                        break
            
            if os.path.exists(class_dir):
                class_idx = self.class_mapping[class_name]
                
                for img_file in os.listdir(class_dir):
                    if self._is_image_file(img_file):
                        self.image_paths.append(os.path.join(class_dir, img_file))
                        self.labels.append(class_idx)
        
        print(f"Loaded {len(self.image_paths)} images from {self.data_dir}")
        for class_name in train_config.CLASS_NAMES:
            class_idx = self.class_mapping[class_name]
            count = self.labels.count(class_idx)
            print(f"  - {class_name}: {count} images")
    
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
    num_workers = num_workers or train_config.NUM_WORKERS
    
    transforms = get_data_transforms()
    
    image_datasets = {}
    dataloaders = {}
    
    for phase in ['train', 'val', 'test']:
        data_dir = getattr(train_config, f'{phase.upper()}_DIR')
        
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
    if train_config.USE_GPU and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device

if __name__ == '__main__':
    print("Testing data module...")
    print()
    
    from train_config import create_directories
    create_directories()
    
    print("\nChecking data transforms...")
    transforms = get_data_transforms()
    print(f"Train transform: {transforms['train']}")
    print(f"Val transform: {transforms['val']}")
    
    print("\nChecking device...")
    device = get_device()
    print(f"Device: {device}")
    
    print("\nClass names:")
    for i, name in enumerate(get_class_names()):
        print(f"  {i}: {name}")
