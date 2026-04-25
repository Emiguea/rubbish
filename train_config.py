import os
import platform

class TrainingConfig:
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    VAL_DIR = os.path.join(DATA_DIR, 'val')
    TEST_DIR = os.path.join(DATA_DIR, 'test')
    
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    MODEL_PATH = os.path.join(MODEL_DIR, 'garbage_model.pth')
    BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'garbage_model_best.pth')
    
    MULTI_VIEW_CONFIG = {
        'enabled': True,
        'views': ['top_view', 'side_view', 'angle_45_view'],
        'view_names': {
            'top_view': '顶部俯视（垃圾桶视角）',
            'side_view': '侧面平视（投放口视角）',
            'angle_45_view': '45度斜拍（手持手机视角）'
        },
        'fusion_method': 'attention',
        'required_views': 3,
    }
    
    DEPTH_CONFIG = {
        'enabled': True,
        'use_rgbd': True,
        'depth_channels': 1,
        'depth_normalize': {'mean': [0.5], 'std': [0.5]},
        'hollow_detection': {
            'enabled': True,
            'depth_threshold': 0.3,
            'volume_ratio_threshold': 0.6
        },
        'volume_estimation': {
            'enabled': True,
            'unit': 'cubic_cm',
            'calibration_factor': 1.0
        }
    }
    
    CLASS_NAMES = [
        '可回收物',
        '有害垃圾',
        '厨余垃圾',
        '其他垃圾'
    ]
    
    CLASS_TO_IDX = {
        '可回收物': 0,
        'recyclable': 0,
        'Recyclable': 0,
        'RECYCLABLE': 0,
        '0': 0,
        0: 0,
        
        '有害垃圾': 1,
        'hazardous': 1,
        'Hazardous': 1,
        'HAZARDOUS': 1,
        '1': 1,
        1: 1,
        
        '厨余垃圾': 2,
        'kitchen': 2,
        'Kitchen': 2,
        'KITCHEN': 2,
        'food': 2,
        'Food': 2,
        'FOOD': 2,
        'organic': 2,
        'Organic': 2,
        'ORGANIC': 2,
        '2': 2,
        2: 2,
        
        '其他垃圾': 3,
        'other': 3,
        'Other': 3,
        'OTHER': 3,
        'residual': 3,
        'Residual': 3,
        'RESIDUAL': 3,
        'trash': 3,
        'Trash': 3,
        'TRASH': 3,
        '3': 3,
        3: 3,
    }
    
    IDX_TO_CLASS = {
        0: '可回收物',
        1: '有害垃圾',
        2: '厨余垃圾',
        3: '其他垃圾'
    }
    
    MODEL_CONFIG = {
        'model_name': 'resnet50',
        'num_classes': 4,
        'image_size': 224,
        'batch_size': 32,
        'num_epochs': 50,
        'learning_rate': 0.001,
        'momentum': 0.9,
        'weight_decay': 0.0001,
        'step_size': 7,
        'gamma': 0.1,
        'freeze_layers': True,
        'unfreeze_after_epoch': 10
    }
    
    DATA_TRANSFORMS = {
        'train': {
            'random_resized_crop': 224,
            'random_horizontal_flip': True,
            'random_rotation': 15,
            'color_jitter': {'brightness': 0.2, 'contrast': 0.2, 'saturation': 0.2, 'hue': 0.1},
            'normalize': {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}
        },
        'val': {
            'resize': 256,
            'center_crop': 224,
            'normalize': {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}
        }
    }
    
    USE_GPU = True
    
    @property
    def DEVICE(self):
        if self.USE_GPU:
            try:
                import torch
                if torch.cuda.is_available():
                    return 'cuda'
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    return 'mps'
            except ImportError:
                pass
        return 'cpu'
    
    @property
    def NUM_WORKERS(self):
        if platform.system() == 'Windows':
            return 0
        try:
            import multiprocessing
            return min(4, multiprocessing.cpu_count())
        except:
            return 0
    
    EARLY_STOPPING = {
        'patience': 10,
        'min_delta': 0.001
    }
    
    CHECKPOINT = {
        'save_best_only': True,
        'monitor': 'val_acc'
    }

def get_device():
    try:
        import torch
        if TrainingConfig.USE_GPU:
            if torch.cuda.is_available():
                print(f"Using GPU: {torch.cuda.get_device_name(0)}")
                return 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                print("Using MPS (Apple Silicon)")
                return 'mps'
        print("Using CPU")
        return 'cpu'
    except ImportError:
        print("PyTorch not available, using CPU mode")
        return 'cpu'

def get_num_workers():
    if platform.system() == 'Windows':
        print("Windows detected: setting NUM_WORKERS = 0 (avoids multiprocessing issues)")
        return 0
    try:
        import multiprocessing
        workers = min(4, multiprocessing.cpu_count())
        print(f"Setting NUM_WORKERS = {workers}")
        return workers
    except:
        return 0

def create_directories():
    dirs = [
        TrainingConfig.DATA_DIR,
        TrainingConfig.TRAIN_DIR,
        TrainingConfig.VAL_DIR,
        TrainingConfig.TEST_DIR,
        TrainingConfig.MODEL_DIR
    ]
    
    for class_name in TrainingConfig.CLASS_NAMES:
        dirs.append(os.path.join(TrainingConfig.TRAIN_DIR, class_name))
        dirs.append(os.path.join(TrainingConfig.VAL_DIR, class_name))
        dirs.append(os.path.join(TrainingConfig.TEST_DIR, class_name))
    
    for dir_path in dirs:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"Created directory: {dir_path}")

train_config = TrainingConfig()

if __name__ == '__main__':
    create_directories()
    print("\n" + "=" * 60)
    print("Configuration Summary")
    print("=" * 60)
    print(f"\nData directory: {TrainingConfig.DATA_DIR}")
    print(f"Model directory: {TrainingConfig.MODEL_DIR}")
    print(f"Device: {train_config.DEVICE}")
    print(f"Num workers: {train_config.NUM_WORKERS}")
    print(f"\nClass mapping:")
    for idx, name in TrainingConfig.IDX_TO_CLASS.items():
        print(f"  {idx}: {name}")
    print("\n" + "=" * 60)
