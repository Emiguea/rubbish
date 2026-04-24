import io
from PIL import Image
import torch
from torchvision import transforms
from config import config

class ImagePreprocessor:
    def __init__(self):
        self.image_size = config.MODEL_CONFIG['image_size']
        self.mean = config.MODEL_CONFIG['mean']
        self.std = config.MODEL_CONFIG['std']
        
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
        
        self.eval_transform = transforms.Compose([
            transforms.Resize(int(self.image_size * 1.125)),
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
    
    def load_image(self, image_input):
        if isinstance(image_input, str):
            image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, bytes):
            image = Image.open(io.BytesIO(image_input)).convert('RGB')
        elif isinstance(image_input, Image.Image):
            image = image_input.convert('RGB')
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        return image
    
    def preprocess(self, image_input, use_eval_transform=False):
        image = self.load_image(image_input)
        
        if use_eval_transform:
            tensor = self.eval_transform(image)
        else:
            tensor = self.transform(image)
        
        tensor = tensor.unsqueeze(0)
        
        return tensor, image
    
    def preprocess_batch(self, image_list, use_eval_transform=False):
        tensors = []
        images = []
        
        for img_input in image_list:
            tensor, image = self.preprocess(img_input, use_eval_transform)
            tensors.append(tensor)
            images.append(image)
        
        batch_tensor = torch.cat(tensors, dim=0)
        return batch_tensor, images

preprocessor = ImagePreprocessor()
