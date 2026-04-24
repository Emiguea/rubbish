import os

class TrainingConfig:
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    VAL_DIR = os.path.join(DATA_DIR, 'val')
    TEST_DIR = os.path.join(DATA_DIR, 'test')
    
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    MODEL_PATH = os.path.join(MODEL_DIR, 'garbage_model.pth')
    BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'garbage_model_best.pth')
    
    CLASS_NAMES = [
        '可回收物',
        '有害垃圾',
        '厨余垃圾',
        '其他垃圾'
    ]
    
    CLASS_FOLDERS = {
        '可回收物': ['recyclable', '可回收物', '0'],
        '有害垃圾': ['hazardous', '有害垃圾', '1'],
        '厨余垃圾': ['kitchen', '厨余垃圾', '2', 'food'],
        '其他垃圾': ['other', '其他垃圾', '3', 'residual']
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
    
    DEVICE = 'cuda'
    USE_GPU = True
    NUM_WORKERS = 4
    
    EARLY_STOPPING = {
        'patience': 10,
        'min_delta': 0.001
    }
    
    CHECKPOINT = {
        'save_best_only': True,
        'monitor': 'val_acc'
    }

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
    print("\nDirectories created successfully!")
    print(f"\nData directory: {TrainingConfig.DATA_DIR}")
    print(f"Model directory: {TrainingConfig.MODEL_DIR}")
