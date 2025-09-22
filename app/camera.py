import cv2
import logging
from loguru import logger
import time
from typing import Optional, Tuple
import numpy as np

class Camera:
    def __init__(self, camera_id: int = 0, width: int = 640, height: int = 480):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.cap = None
        self.is_initialized = False
        
    def initialize(self) -> bool:
        """Инициализация камеры"""
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            
            if not self.cap.isOpened():
                logger.error(f"Не удалось открыть камеру {self.camera_id}")
                return False
                
            # Тестовый захват кадра
            ret, frame = self.cap.read()
            if not ret:
                logger.error("Не удалось получить кадр с камеры")
                return False
                
            self.is_initialized = True
            logger.info(f"Камера {self.camera_id} инициализирована ({self.width}x{self.height})")
            return True
            
        except Exception as e:
            logger.error(f"Ошибка инициализации камеры: {e}")
            return False
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """Захват одного кадра"""
        if not self.is_initialized:
            if not self.initialize():
                return None
                
        try:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                return frame
            else:
                logger.warning("Не удалось захватить кадр")
                return None
        except Exception as e:
            logger.error(f"Ошибка захвата кадра: {e}")
            return None
    
    def release(self):
        """Освобождение ресурсов камеры"""
        if self.cap is not None:
            self.cap.release()
            self.is_initialized = False
            logger.info("Камера освобождена")

def test_camera():
    """Тест работы камеры"""
    cam = Camera()
    if cam.initialize():
        frame = cam.capture_frame()
        if frame is not None:
            print(f"Кадр захвачен: {frame.shape}")
            cv2.imwrite("test_frame.jpg", frame)
            print("Тестовый кадр сохранен как test_frame.jpg")
        cam.release()
    else:
        print("Камера не доступна")

if __name__ == "__main__":
    test_camera()