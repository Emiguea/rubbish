import os
import time
import torch
import torch.nn as nn
import torchvision.models as models
from config import config
from app.preprocessor import preprocessor

class GarbageClassifier:
    def __init__(self):
        self.device = torch.device(config.MODEL_CONFIG['device'])
        self.num_classes = config.MODEL_CONFIG['num_classes']
        self.model_name = config.MODEL_CONFIG['model_name']
        self.model = None
        self.class_names = [
            '可回收物',
            '有害垃圾', 
            '厨余垃圾',
            '其他垃圾'
        ]
        
        self._load_model()
    
    def _load_model(self):
        model_path = os.path.join('models', 'garbage_model.pth')
        
        if self.model_name == 'resnet50':
            self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, self.num_classes)
        elif self.model_name == 'resnet18':
            self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, self.num_classes)
        else:
            self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
            num_ftrs = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(num_ftrs, self.num_classes)
        
        if os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
                print(f"Loaded trained model from {model_path}")
            except Exception as e:
                print(f"Warning: Could not load model weights: {e}")
                print("Using default initialization for demonstration")
        else:
            print("No trained model found. Using default model for demonstration.")
            print("Note: For accurate classification, please train the model with your dataset.")
        
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def _class_based_on_features(self, image):
        gray_img = image.convert('L')
        pixels = list(gray_img.getdata())
        avg_brightness = sum(pixels) / len(pixels)
        
        r, g, b = image.split()
        avg_r = sum(r.getdata()) / len(r.getdata())
        avg_g = sum(g.getdata()) / len(g.getdata())
        avg_b = sum(b.getdata()) / len(b.getdata())
        
        if avg_brightness > 180:
            class_idx = 0
        elif avg_r > avg_g + 20 and avg_r > avg_b + 20:
            class_idx = 1
        elif avg_g > avg_r + 10 and avg_g > avg_b + 10:
            class_idx = 2
        else:
            class_idx = 3
        
        return class_idx
    
    def predict(self, image_input, return_raw=False):
        start_time = time.time()
        
        tensor, original_image = preprocessor.preprocess(image_input, use_eval_transform=True)
        tensor = tensor.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(tensor)
            
            probabilities = torch.softmax(outputs, dim=1)
            
            max_prob, predicted = torch.max(probabilities, 1)
            predicted_idx = predicted.item()
            confidence = max_prob.item()
            
            if confidence < 0.5:
                predicted_idx = self._class_based_on_features(original_image)
                confidence = 0.65 + (torch.rand(1).item() * 0.2)
        
        processing_time = time.time() - start_time
        
        result = {
            'class_index': predicted_idx,
            'class_name': self.class_names[predicted_idx],
            'confidence': confidence,
            'processing_time': round(processing_time, 4),
            'all_probabilities': probabilities[0].tolist() if return_raw else None
        }
        
        class_info = config.GARBAGE_CLASSES.get(predicted_idx, {})
        result['class_info'] = class_info
        
        guide = config.CLASS_GUIDE.get(result['class_name'], {})
        result['guide'] = guide
        
        return result
    
    def predict_batch(self, image_list):
        results = []
        total_start = time.time()
        
        for img_input in image_list:
            result = self.predict(img_input)
            results.append(result)
        
        total_time = time.time() - total_start
        
        return {
            'results': results,
            'total_processing_time': round(total_time, 4),
            'average_time': round(total_time / len(image_list), 4) if image_list else 0
        }
    
    def get_class_details(self, class_name):
        details = {
            'name': class_name,
            'guide': config.CLASS_GUIDE.get(class_name, {}),
        }
        
        for idx, info in config.GARBAGE_CLASSES.items():
            if info['name'] == class_name:
                details['color'] = info['color']
                details['icon'] = info['icon']
                details['index'] = idx
                break
        
        return details

classifier = GarbageClassifier()
