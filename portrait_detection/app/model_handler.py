import torch
import torch.nn as nn
from torchvision import transforms
import timm
from PIL import Image
import numpy as np
import cv2
from loguru import logger
from pathlib import Path
import json

class PortraitModel:
    def __init__(self, model_path: str, image_size: int = 128):
        self.model_path = model_path
        self.image_size = image_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.class_names = ['other', 'portrait']
        self.transform = self._get_transforms()
        self.is_loaded = False
        
    def _get_transforms(self):
        """Аугментации для инференса (такие же как при валидации)"""
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def load_model(self) -> bool:
        """Загрузка модели"""
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Создание модели (аналогично train_convnext_portrait.py)
            self.model = timm.create_model(
                'convnext_tiny', 
                pretrained=False, 
                num_classes=2,
                in_chans=3
            )
            
            # Загрузка весов
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
                
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Модель загружена на {self.device}")
            self.is_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"Ошибка загрузки модели: {e}")
            return False
    
    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """Препроцессинг изображения"""
        # Конвертация BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        tensor = self.transform(pil_image)
        return tensor.unsqueeze(0)  # Add batch dimension
    
    def predict(self, image: np.ndarray) -> dict:
        """Предсказание на одном изображении"""
        if not self.is_loaded:
            if not self.load_model():
                return {"error": "Модель не загружена"}
        
        try:
            tensor = self.preprocess_image(image)
            tensor = tensor.to(self.device)
            
            with torch.no_grad():
                outputs = self.model(tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
            result = {
                "class_id": predicted.item(),
                "class_name": self.class_names[predicted.item()],
                "confidence": confidence.item(),
                "is_portrait": bool(predicted.item() == 1),
                "probabilities": {
                    'other': probabilities[0][0].item(),
                    'portrait': probabilities[0][1].item()
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Ошибка предсказания: {e}")
            return {"error": str(e)}
    
    def test_model(self):
        """Тест модели"""
        # Создание тестового изображения
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = self.predict(test_image)
        print("Тест модели:", result)
        return result

if __name__ == "__main__":
    model = PortraitModel("model/final_model (1).pth")
    model.test_model()