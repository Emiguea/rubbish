import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import torchvision.models as models
from torch.utils.tensorboard import SummaryWriter

from train_config import train_config
from data_loader import get_data_loaders, get_device, get_class_names
from multi_view_model import create_multi_view_model, MultiViewLoss

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop

def create_model(num_classes, freeze_layers=True):
    print(f"\nCreating model: ResNet50")
    print(f"Number of classes: {num_classes}")
    print(f"Freeze layers: {freeze_layers}")
    
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    
    if freeze_layers:
        for param in model.parameters():
            param.requires_grad = False
    
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes)
    )
    
    print(f"\nModel architecture:")
    print(f"  Input: (3, 224, 224)")
    print(f"  Features: {num_ftrs}")
    print(f"  FC Layer 1: {num_ftrs} -> 512")
    print(f"  FC Layer 2: 512 -> {num_classes}")
    
    return model

def unfreeze_model(model):
    print("\nUnfreezing model layers for fine-tuning...")
    for param in model.parameters():
        param.requires_grad = True
    print("All layers are now trainable")

def train_model(model, dataloaders, criterion, optimizer, scheduler, device, 
                num_epochs=25, unfreeze_after_epoch=10):
    
    since = time.time()
    
    writer = SummaryWriter(os.path.join(train_config.MODEL_DIR, 'logs'))
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_loss = float('inf')
    
    early_stopping = EarlyStopping(
        patience=train_config.EARLY_STOPPING['patience'],
        min_delta=train_config.EARLY_STOPPING['min_delta']
    )
    
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []
    
    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch + 1}/{num_epochs}')
        print('-' * 30)
        
        if epoch == unfreeze_after_epoch and train_config.MODEL_CONFIG['freeze_layers']:
            unfreeze_model(model)
            optimizer = optim.SGD(
                model.parameters(),
                lr=train_config.MODEL_CONFIG['learning_rate'] / 10,
                momentum=train_config.MODEL_CONFIG['momentum'],
                weight_decay=train_config.MODEL_CONFIG['weight_decay']
            )
            scheduler = lr_scheduler.StepLR(
                optimizer,
                step_size=train_config.MODEL_CONFIG['step_size'],
                gamma=train_config.MODEL_CONFIG['gamma']
            )
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
            
            running_loss = 0.0
            running_corrects = 0
            
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            
            if phase == 'train':
                scheduler.step()
            
            dataset_size = len(dataloaders[phase].dataset)
            epoch_loss = running_loss / dataset_size
            epoch_acc = running_corrects.double() / dataset_size
            
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            writer.add_scalar(f'{phase}/loss', epoch_loss, epoch)
            writer.add_scalar(f'{phase}/accuracy', epoch_acc, epoch)
            
            if phase == 'train':
                train_loss_history.append(epoch_loss)
                train_acc_history.append(epoch_acc)
            else:
                val_loss_history.append(epoch_loss)
                val_acc_history.append(epoch_acc)
            
            if phase == 'val':
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                
                if early_stopping(epoch_loss):
                    print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                    break
        
        if early_stopping.early_stop:
            break
    
    time_elapsed = time.time() - since
    print(f'\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')
    print(f'Best val Loss: {best_loss:.4f}')
    
    writer.close()
    
    model.load_state_dict(best_model_wts)
    
    history = {
        'train_loss': train_loss_history,
        'val_loss': val_loss_history,
        'train_acc': train_acc_history,
        'val_acc': val_acc_history,
        'best_acc': best_acc,
        'best_loss': best_loss,
        'training_time': time_elapsed
    }
    
    return model, history

def save_model(model, path, history=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    save_dict = {
        'model_state_dict': model.state_dict(),
        'class_names': get_class_names(),
        'num_classes': len(get_class_names()),
        'input_size': train_config.MODEL_CONFIG['image_size'],
        'model_name': train_config.MODEL_CONFIG['model_name']
    }
    
    if history:
        save_dict['history'] = {
            'train_loss': [float(x) for x in history['train_loss']],
            'val_loss': [float(x) for x in history['val_loss']],
            'train_acc': [float(x.cpu().numpy()) if hasattr(x, 'cpu') else float(x) for x in history['train_acc']],
            'val_acc': [float(x.cpu().numpy()) if hasattr(x, 'cpu') else float(x) for x in history['val_acc']],
            'best_acc': float(history['best_acc'].cpu().numpy()) if hasattr(history['best_acc'], 'cpu') else float(history['best_acc']),
            'best_loss': float(history['best_loss']),
            'training_time': float(history['training_time'])
        }
    
    torch.save(save_dict, path)
    print(f'\nModel saved to: {path}')

def train_multi_view_model(model, dataloaders, criterion, optimizer, scheduler, device, 
                           num_epochs=25, unfreeze_after_epoch=10):
    
    since = time.time()
    
    writer = SummaryWriter(os.path.join(train_config.MODEL_DIR, 'logs_multi_view'))
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_loss = float('inf')
    
    early_stopping = EarlyStopping(
        patience=train_config.EARLY_STOPPING['patience'],
        min_delta=train_config.EARLY_STOPPING['min_delta']
    )
    
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []
    
    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch + 1}/{num_epochs}')
        print('-' * 30)
        
        if epoch == unfreeze_after_epoch and train_config.MODEL_CONFIG['freeze_layers']:
            model.unfreeze_encoders()
            print("\nUnfreezing view encoders for fine-tuning...")
            optimizer = optim.SGD(
                model.parameters(),
                lr=train_config.MODEL_CONFIG['learning_rate'] / 10,
                momentum=train_config.MODEL_CONFIG['momentum'],
                weight_decay=train_config.MODEL_CONFIG['weight_decay']
            )
            scheduler = lr_scheduler.StepLR(
                optimizer,
                step_size=train_config.MODEL_CONFIG['step_size'],
                gamma=train_config.MODEL_CONFIG['gamma']
            )
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
            
            running_loss = 0.0
            running_corrects = 0
            
            for batch in dataloaders[phase]:
                views = batch['views']
                labels = batch['labels'].to(device)
                depth_info = batch.get('depth_info', None)
                
                for view in views:
                    views[view] = views[view].to(device)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(views, depth_info)
                    loss_dict = criterion(outputs, labels, depth_info)
                    loss = loss_dict['total_loss']
                    
                    _, preds = torch.max(outputs['logits'], 1)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                
                running_loss += loss.item() * labels.size(0)
                running_corrects += torch.sum(preds == labels.data)
            
            if phase == 'train':
                scheduler.step()
            
            dataset_size = len(dataloaders[phase].dataset)
            epoch_loss = running_loss / dataset_size
            epoch_acc = running_corrects.double() / dataset_size
            
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            writer.add_scalar(f'{phase}/loss', epoch_loss, epoch)
            writer.add_scalar(f'{phase}/accuracy', epoch_acc, epoch)
            
            if phase == 'train':
                train_loss_history.append(epoch_loss)
                train_acc_history.append(epoch_acc)
            else:
                val_loss_history.append(epoch_loss)
                val_acc_history.append(epoch_acc)
            
            if phase == 'val':
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                
                if early_stopping(epoch_loss):
                    print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                    break
        
        if early_stopping.early_stop:
            break
    
    time_elapsed = time.time() - since
    print(f'\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')
    print(f'Best val Loss: {best_loss:.4f}')
    
    writer.close()
    
    model.load_state_dict(best_model_wts)
    
    history = {
        'train_loss': train_loss_history,
        'val_loss': val_loss_history,
        'train_acc': train_acc_history,
        'val_acc': val_acc_history,
        'best_acc': best_acc,
        'best_loss': best_loss,
        'training_time': time_elapsed
    }
    
    return model, history


def main():
    use_multi_view = train_config.MULTI_VIEW_CONFIG['enabled']
    
    if use_multi_view:
        print("=" * 60)
        print("  Multi-View RGB-D Training for Garbage Classification")
        print("=" * 60)
        print(f"\nViews: {train_config.MULTI_VIEW_CONFIG['view_names']}")
        print(f"Depth enabled: {train_config.DEPTH_CONFIG['enabled']}")
    else:
        print("=" * 60)
        print("  Transfer Learning Training for Garbage Classification")
        print("=" * 60)
    
    print("\n[1/5] Initializing...")
    device = get_device()
    
    print("\n[2/5] Loading data...")
    dataloaders, datasets = get_data_loaders(
        use_multi_view=use_multi_view,
        use_depth=train_config.DEPTH_CONFIG['enabled']
    )
    
    if 'train' not in dataloaders or len(dataloaders['train'].dataset) == 0:
        print("\n" + "!" * 60)
        print("WARNING: No training data found!")
        print("!" * 60)
        
        if use_multi_view:
            print("\nPlease place your multi-view dataset in the following structure:")
            print(f"""
data/
├── train/
│   ├── 可回收物/
│   │   ├── sample_001/
│   │   │   ├── top_view_rgb.jpg
│   │   │   ├── top_view_depth.npy
│   │   │   ├── side_view_rgb.jpg
│   │   │   ├── side_view_depth.npy
│   │   │   ├── angle_45_view_rgb.jpg
│   │   │   └── angle_45_view_depth.npy
│   │   └── sample_002/
│   │       └── ...
│   ├── 有害垃圾/
│   ├── 厨余垃圾/
│   └── 其他垃圾/
├── val/
│   └── ...
└── test/
    └── ...
""")
        else:
            print("\nPlease place your dataset in the following structure:")
            print(f"""
data/
├── train/
│   ├── 可回收物/
│   ├── 有害垃圾/
│   ├── 厨余垃圾/
│   └── 其他垃圾/
├── val/
│   ├── 可回收物/
│   ├── 有害垃圾/
│   ├── 厨余垃圾/
│   └── 其他垃圾/
└── test/
    ├── 可回收物/
    ├── 有害垃圾/
    ├── 厨余垃圾/
    └── 其他垃圾/
""")
        print("\nOr run 'python generate_sample_data.py' to create sample data.")
        return
    
    print("\n[3/5] Creating model...")
    if use_multi_view:
        model = create_multi_view_model(
            num_classes=len(get_class_names()),
            use_depth=train_config.DEPTH_CONFIG['enabled'],
            backbone_name=train_config.MODEL_CONFIG['model_name'],
            pretrained=True,
            freeze_backbone=train_config.MODEL_CONFIG['freeze_layers']
        )
    else:
        model = create_model(
            num_classes=len(get_class_names()),
            freeze_layers=train_config.MODEL_CONFIG['freeze_layers']
        )
    model = model.to(device)
    
    print("\n[4/5] Setting up training...")
    if use_multi_view:
        criterion = MultiViewLoss(
            num_classes=len(get_class_names()),
            lambda_class=1.0,
            lambda_hollow=0.1,
            lambda_volume=0.05
        )
    else:
        criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.SGD(
        model.parameters(),
        lr=train_config.MODEL_CONFIG['learning_rate'],
        momentum=train_config.MODEL_CONFIG['momentum'],
        weight_decay=train_config.MODEL_CONFIG['weight_decay']
    )
    
    scheduler = lr_scheduler.StepLR(
        optimizer,
        step_size=train_config.MODEL_CONFIG['step_size'],
        gamma=train_config.MODEL_CONFIG['gamma']
    )
    
    print(f"\nTraining configuration:")
    print(f"  Model type: {'Multi-View RGB-D' if use_multi_view else 'Single View RGB'}")
    print(f"  Epochs: {train_config.MODEL_CONFIG['num_epochs']}")
    print(f"  Batch size: {train_config.MODEL_CONFIG['batch_size']}")
    print(f"  Learning rate: {train_config.MODEL_CONFIG['learning_rate']}")
    print(f"  Momentum: {train_config.MODEL_CONFIG['momentum']}")
    print(f"  Weight decay: {train_config.MODEL_CONFIG['weight_decay']}")
    print(f"  Freeze layers: {train_config.MODEL_CONFIG['freeze_layers']}")
    print(f"  Unfreeze after: {train_config.MODEL_CONFIG['unfreeze_after_epoch']} epochs")
    
    print("\n[5/5] Starting training...")
    if use_multi_view:
        model, history = train_multi_view_model(
            model=model,
            dataloaders=dataloaders,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            num_epochs=train_config.MODEL_CONFIG['num_epochs'],
            unfreeze_after_epoch=train_config.MODEL_CONFIG['unfreeze_after_epoch']
        )
    else:
        model, history = train_model(
            model=model,
            dataloaders=dataloaders,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            num_epochs=train_config.MODEL_CONFIG['num_epochs'],
            unfreeze_after_epoch=train_config.MODEL_CONFIG['unfreeze_after_epoch']
        )
    
    print("\nSaving model...")
    save_model(model, train_config.MODEL_PATH, history)
    save_model(model, train_config.BEST_MODEL_PATH, history)
    
    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"\nModel saved to: {train_config.MODEL_DIR}")
    print(f"Best accuracy: {history['best_acc']:.4f}")
    print(f"Training time: {history['training_time']/60:.2f} minutes")
    
    print("\nNext steps:")
    print("1. Run 'python app.py' to start the web application")
    print("2. The application will automatically load the trained model")

if __name__ == '__main__':
    main()
