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

def test_camera_with_stream(camera_id=0, duration=30):
    """
    Тест камеры с видеопотоком и информацией
    """
    cam = Camera(camera_id)
    
    if not cam.initialize():
        print("❌ Камера не инициализирована")
        return False
    
    print("✅ Камера инициализирована")
    print("🎮 Управление:")
    print("  'q' - выход")
    print("  's' - сохранить кадр")
    print("  'i' - показать/скрыть информацию")
    
    frame_count = 0
    start_time = time.time()
    show_info = True
    
    try:
        while True:
            frame = cam.capture_frame()
            if frame is None:
                print("❌ Ошибка захвата кадра")
                break
            
            frame_count += 1
            
            # Копия для отображения
            display_frame = frame.copy()
            
            # Добавление информации
            if show_info:
                elapsed_time = time.time() - start_time
                fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                
                info_text = [
                    f"Camera: {camera_id}",
                    f"FPS: {fps:.1f}",
                    f"Frames: {frame_count}",
                    f"Size: {frame.shape[1]}x{frame.shape[0]}"
                ]
                
                for i, text in enumerate(info_text):
                    cv2.putText(display_frame, text, 
                               (10, 30 + i*30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                               (0, 255, 0), 2)
            
            # Отображение
            cv2.imshow('Camera Stream Test', display_frame)
            
            # Обработка клавиш
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"camera_{camera_id}_test.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Сохранено: {filename}")
            elif key == ord('i'):
                show_info = not show_info
                print(f"ℹ️  Информация: {'ВКЛ' if show_info else 'ВЫКЛ'}")
    
    except KeyboardInterrupt:
        print("\n⏹️  Прервано")
    
    finally:
        cam.release()
        cv2.destroyAllWindows()
        
        total_time = time.time() - start_time
        print(f"\n📊 Статистика: {frame_count} кадров за {total_time:.1f} сек")
    
    return True

if __name__ == "__main__":
    test_camera_with_stream()