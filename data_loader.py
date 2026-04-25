import os
import platform
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torch
import torch.nn.functional as F

from train_config import train_config, get_device as config_get_device, get_num_workers
from class_utils import ClassNameMapper, normalize_class_name, suggest_close_class

class GarbageDataset(Dataset):
    def __init__(self, data_dir, transform=None, class_mapping=None):
        self.data_dir = data_dir
        self.transform = transform
        self.class_mapping = class_mapping or train_config.CLASS_TO_IDX
        
        self.class_name_mapper = ClassNameMapper(
            self.class_mapping,
            train_config.IDX_TO_CLASS
        )
        
        self.image_paths = []
        self.labels = []
        self.found_classes = set()
        
        self._load_dataset()
    
    def _get_class_idx(self, folder_name):
        class_idx, normalized_name = self.class_name_mapper.get_idx(folder_name)
        
        if class_idx is None:
            suggestions = self.class_name_mapper.suggest(folder_name, n=3, cutoff=0.5)
            if suggestions:
                print(f"    提示: 文件夹 '{folder_name}' 未识别，您是指: {self.class_name_mapper.format_suggestions(suggestions)} 吗?")
            else:
                print(f"    提示: 文件夹 '{folder_name}' 未识别，有效的类别名称包括: {list(train_config.IDX_TO_CLASS.values())}")
        
        return class_idx
    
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


class DepthProcessor:
    def __init__(self, config=None):
        self.config = config or train_config.DEPTH_CONFIG
        self.depth_mean = self.config['depth_normalize']['mean']
        self.depth_std = self.config['depth_normalize']['std']
        
    def load_depth_map(self, depth_path):
        try:
            if depth_path.endswith('.npy'):
                depth_map = np.load(depth_path)
            else:
                depth_img = Image.open(depth_path)
                depth_map = np.array(depth_img, dtype=np.float32)
                
                if len(depth_map.shape) == 3:
                    depth_map = depth_map.mean(axis=2)
            
            if depth_map.max() > 1.0:
                depth_map = depth_map / 255.0
                
            return depth_map
        except Exception as e:
            print(f"Error loading depth map {depth_path}: {e}")
            return np.ones((224, 224), dtype=np.float32) * 0.5
    
    def normalize_depth(self, depth_map):
        depth_tensor = torch.from_numpy(depth_map).float().unsqueeze(0)
        depth_tensor = (depth_tensor - self.depth_mean[0]) / self.depth_std[0]
        return depth_tensor
    
    def detect_hollow(self, depth_map, rgb_image=None):
        if not self.config['hollow_detection']['enabled']:
            return False, 0.0
        
        depth_threshold = self.config['hollow_detection']['depth_threshold']
        volume_ratio_threshold = self.config['hollow_detection']['volume_ratio_threshold']
        
        valid_depth_mask = depth_map > 0
        if not valid_depth_mask.any():
            return False, 0.0
        
        mean_depth = depth_map[valid_depth_mask].mean()
        std_depth = depth_map[valid_depth_mask].std()
        
        depth_variance = std_depth / (mean_depth + 1e-8)
        
        flat_regions = (np.abs(depth_map - mean_depth) < depth_threshold).astype(float)
        flat_ratio = flat_regions.mean()
        
        edge_regions = self._detect_edges(depth_map)
        edge_ratio = edge_regions.mean()
        
        hollow_score = (depth_variance * 0.4 + edge_ratio * 0.3 + (1 - flat_ratio) * 0.3)
        is_hollow = hollow_score > volume_ratio_threshold
        
        return is_hollow, hollow_score
    
    def _detect_edges(self, depth_map):
        depth_tensor = torch.from_numpy(depth_map).float().unsqueeze(0).unsqueeze(0)
        
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        
        grad_x = F.conv2d(depth_tensor, sobel_x, padding=1)
        grad_y = F.conv2d(depth_tensor, sobel_y, padding=1)
        
        edge_magnitude = torch.sqrt(grad_x.pow(2) + grad_y.pow(2)).squeeze().numpy()
        edge_magnitude = (edge_magnitude - edge_magnitude.min()) / (edge_magnitude.max() - edge_magnitude.min() + 1e-8)
        
        return edge_magnitude
    
    def estimate_volume(self, depth_map, camera_intrinsics=None):
        if not self.config['volume_estimation']['enabled']:
            return 0.0
        
        calibration_factor = self.config['volume_estimation']['calibration_factor']
        
        valid_depth_mask = depth_map > 0
        if not valid_depth_mask.any():
            return 0.0
        
        valid_depths = depth_map[valid_depth_mask]
        
        min_depth = valid_depths.min()
        max_depth = valid_depths.max()
        depth_range = max_depth - min_depth
        
        area_estimate = np.sum(valid_depth_mask) * (1.0 / 224.0) * (1.0 / 224.0)
        
        volume = area_estimate * depth_range * calibration_factor * 1000
        
        return volume


class MultiViewRGBDDataset(Dataset):
    def __init__(self, data_dir, transform=None, depth_transform=None, class_mapping=None, use_depth=True):
        self.data_dir = data_dir
        self.transform = transform
        self.depth_transform = depth_transform
        self.class_mapping = class_mapping or train_config.CLASS_TO_IDX
        self.use_depth = use_depth and train_config.DEPTH_CONFIG['enabled']
        
        self.class_name_mapper = ClassNameMapper(
            self.class_mapping,
            train_config.IDX_TO_CLASS
        )
        
        self.views = train_config.MULTI_VIEW_CONFIG['views']
        self.required_views = train_config.MULTI_VIEW_CONFIG['required_views']
        
        self.depth_processor = DepthProcessor()
        
        self.samples = []
        self.labels = []
        self.found_classes = set()
        
        self._load_dataset()
    
    def _get_class_idx(self, folder_name):
        class_idx, normalized_name = self.class_name_mapper.get_idx(folder_name)
        
        if class_idx is None:
            suggestions = self.class_name_mapper.suggest(folder_name, n=3, cutoff=0.5)
            if suggestions:
                print(f"    提示: 文件夹 '{folder_name}' 未识别，您是指: {self.class_name_mapper.format_suggestions(suggestions)} 吗?")
            else:
                print(f"    提示: 文件夹 '{folder_name}' 未识别，有效的类别名称包括: {list(train_config.IDX_TO_CLASS.values())}")
        
        return class_idx
    
    def _load_dataset(self):
        if not os.path.exists(self.data_dir):
            print(f"Warning: Directory not found: {self.data_dir}")
            return
        
        items = os.listdir(self.data_dir)
        folders = [item for item in items 
                  if os.path.isdir(os.path.join(self.data_dir, item))]
        
        if not folders:
            print(f"Warning: No subdirectories found in {self.data_dir}")
            print(f"Expected structure: {self.data_dir}/[class_name]/[sample_id]/[view_images]")
            return
        
        for folder_name in folders:
            class_idx = self._get_class_idx(folder_name)
            
            if class_idx is not None:
                class_dir = os.path.join(self.data_dir, folder_name)
                class_name = train_config.IDX_TO_CLASS.get(class_idx, folder_name)
                self.found_classes.add(class_idx)
                
                sample_count = 0
                for sample_id in os.listdir(class_dir):
                    sample_dir = os.path.join(class_dir, sample_id)
                    if os.path.isdir(sample_dir):
                        if self._check_sample_views(sample_dir):
                            self.samples.append(sample_dir)
                            self.labels.append(class_idx)
                            sample_count += 1
                
                print(f"  Found class '{class_name}' (idx={class_idx}): {sample_count} samples in folder '{folder_name}'")
            else:
                print(f"  Warning: Unrecognized folder '{folder_name}' - skipping")
                print(f"    Expected folder names: {list(train_config.CLASS_TO_IDX.keys())[:20]}...")
        
        print(f"\nLoaded {len(self.samples)} multi-view samples from {self.data_dir}")
        
        for idx in sorted(train_config.IDX_TO_CLASS.keys()):
            class_name = train_config.IDX_TO_CLASS[idx]
            count = self.labels.count(idx)
            status = "✓" if idx in self.found_classes else "✗"
            print(f"  {status} {class_name}: {count} samples")
        
        missing_classes = set(train_config.IDX_TO_CLASS.keys()) - self.found_classes
        if missing_classes:
            print(f"\nWarning: Missing classes: {[train_config.IDX_TO_CLASS[idx] for idx in missing_classes]}")
    
    def _check_sample_views(self, sample_dir):
        found_views = 0
        for view in self.views:
            rgb_path = os.path.join(sample_dir, f"{view}_rgb.jpg")
            if not os.path.exists(rgb_path):
                rgb_path = os.path.join(sample_dir, f"{view}_rgb.png")
            if os.path.exists(rgb_path):
                found_views += 1
        
        return found_views >= self.required_views
    
    def _is_image_file(self, filename):
        valid_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp', '.npy'}
        return os.path.splitext(filename.lower())[1] in valid_extensions
    
    def __len__(self):
        return len(self.samples)
    
    def _load_view_data(self, sample_dir, view):
        rgb_path = os.path.join(sample_dir, f"{view}_rgb.jpg")
        if not os.path.exists(rgb_path):
            rgb_path = os.path.join(sample_dir, f"{view}_rgb.png")
        
        try:
            rgb_image = Image.open(rgb_path).convert('RGB')
        except Exception as e:
            print(f"Error loading RGB image {rgb_path}: {e}")
            rgb_image = Image.new('RGB', (224, 224), (128, 128, 128))
        
        depth_map = None
        depth_path = os.path.join(sample_dir, f"{view}_depth.npy")
        if not os.path.exists(depth_path):
            depth_path = os.path.join(sample_dir, f"{view}_depth.png")
        if not os.path.exists(depth_path):
            depth_path = os.path.join(sample_dir, f"{view}_depth.jpg")
        
        if self.use_depth and os.path.exists(depth_path):
            depth_map = self.depth_processor.load_depth_map(depth_path)
        
        return rgb_image, depth_map
    
    def __getitem__(self, idx):
        sample_dir = self.samples[idx]
        label = self.labels[idx]
        
        view_data = {}
        depth_info = {
            'is_hollow': False,
            'hollow_score': 0.0,
            'estimated_volume': 0.0
        }
        
        for view in self.views:
            rgb_image, depth_map = self._load_view_data(sample_dir, view)
            
            if self.transform:
                rgb_tensor = self.transform(rgb_image)
            else:
                rgb_tensor = transforms.ToTensor()(rgb_image)
            
            if depth_map is not None:
                depth_tensor = self.depth_processor.normalize_depth(depth_map)
                
                is_hollow, hollow_score = self.depth_processor.detect_hollow(depth_map, rgb_image)
                estimated_volume = self.depth_processor.estimate_volume(depth_map)
                
                depth_info['is_hollow'] = is_hollow or depth_info['is_hollow']
                depth_info['hollow_score'] = max(depth_info['hollow_score'], hollow_score)
                depth_info['estimated_volume'] += estimated_volume
                
                rgbd_tensor = torch.cat([rgb_tensor, depth_tensor], dim=0)
                view_data[view] = rgbd_tensor
            else:
                view_data[view] = rgb_tensor
        
        depth_info['estimated_volume'] /= len(self.views)
        
        return {
            'views': view_data,
            'label': label,
            'depth_info': depth_info,
            'sample_dir': sample_dir
        }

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

def get_data_loaders(batch_size=None, num_workers=None, use_multi_view=False, use_depth=False):
    batch_size = batch_size or train_config.MODEL_CONFIG['batch_size']
    
    if num_workers is None:
        num_workers = get_num_workers() if platform.system() != 'Windows' else 0
    
    use_multi_view = use_multi_view or train_config.MULTI_VIEW_CONFIG['enabled']
    use_depth = use_depth or train_config.DEPTH_CONFIG['enabled']
    
    print(f"\nData Loader Configuration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Num workers: {num_workers}")
    print(f"  Multi-view enabled: {use_multi_view}")
    print(f"  Depth enabled: {use_depth}")
    print()
    
    transforms = get_data_transforms()
    
    image_datasets = {}
    dataloaders = {}
    
    for phase in ['train', 'val', 'test']:
        data_dir = getattr(train_config, f'{phase.upper()}_DIR')
        
        print(f"\nLoading {phase} dataset from: {data_dir}")
        print("-" * 60)
        
        if os.path.exists(data_dir):
            if use_multi_view:
                image_datasets[phase] = MultiViewRGBDDataset(
                    data_dir,
                    transform=transforms[phase],
                    use_depth=use_depth
                )
            else:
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
                    pin_memory=torch.cuda.is_available(),
                    collate_fn=multi_view_collate_fn if use_multi_view else None
                )
            else:
                print(f"Warning: No images found in {data_dir}")
        else:
            print(f"Warning: Directory not found: {data_dir}")
    
    return dataloaders, image_datasets


def multi_view_collate_fn(batch):
    views = train_config.MULTI_VIEW_CONFIG['views']
    
    batch_views = {view: [] for view in views}
    batch_labels = []
    batch_depth_info = []
    batch_sample_dirs = []
    
    for sample in batch:
        for view in views:
            batch_views[view].append(sample['views'][view])
        batch_labels.append(sample['label'])
        batch_depth_info.append(sample['depth_info'])
        batch_sample_dirs.append(sample['sample_dir'])
    
    for view in views:
        batch_views[view] = torch.stack(batch_views[view], dim=0)
    
    batch_labels = torch.tensor(batch_labels, dtype=torch.long)
    
    return {
        'views': batch_views,
        'labels': batch_labels,
        'depth_info': batch_depth_info,
        'sample_dirs': batch_sample_dirs
    }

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
