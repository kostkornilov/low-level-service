"""
Основной сервис обнаружения портретов
"""

import requests
import threading
import time
from datetime import datetime
from loguru import logger

from .camera import Camera
from .model_handler import PortraitModel

class DetectionService:
    def __init__(self, model_path: str, camera_id: int = 0, central_server_url: str = None):
        self.model = PortraitModel(model_path)
        self.camera = Camera(camera_id)
        self.central_server_url = central_server_url
        self.is_running = False
        self.thread = None
        
    def start_detection(self, interval: float = 3.0):
        """Запуск периодического обнаружения"""
        if self.is_running:
            logger.warning("⚠️ Обнаружение уже запущено")
            return False
            
        # Инициализация камеры
        if not self.camera.initialize():
            logger.error("❌ Не удалось инициализировать камеру")
            return False
            
        # Проверка модели
        try:
            logger.info("🔄 Загрузка модели...")
            # Здесь можно добавить тест модели если нужно
            logger.info("✅ Модель загружена")
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки модели: {e}")
            return False
            
        # Запуск потока обнаружения
        self.is_running = True
        self.thread = threading.Thread(target=self._detection_loop, args=(interval,))
        self.thread.daemon = True
        self.thread.start()
        
        logger.info(f"🚀 Обнаружение запущено (интервал: {interval}s)")
        return True
        
    def stop_detection(self):
        """Остановка обнаружения"""
        if not self.is_running:
            return
            
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=5)
        self.camera.release()
        logger.info("⏹️ Обнаружение остановлено")
        
    def _detection_loop(self, interval: float):
        """Основной цикл обнаружения"""
        while self.is_running:
            try:
                # Захват кадра
                frame = self.camera.capture_frame()
                if frame is None:
                    logger.warning("⚠️ Не удалось захватить кадр")
                    time.sleep(interval)
                    continue
                
                # Предсказание модели
                result = self.model.predict(frame)
                
                # Добавляем метаданные
                detection_data = {
                    'timestamp': datetime.now().isoformat(),
                    'camera_id': self.camera.camera_id,
                    'class_name': result.get('class_name', 'unknown'),
                    'confidence': result.get('confidence', 0.0),
                    'is_portrait': result.get('is_portrait', False)
                }
                
                # Отправка на центральный сервер
                self._send_to_central_server(detection_data)
                
                # Локальное логирование
                logger.info(
                    f"🔍 {detection_data['class_name']} "
                    f"(уверенность: {detection_data['confidence']:.3f})"
                )
                
            except Exception as e:
                logger.error(f"❌ Ошибка в цикле обнаружения: {e}")
            
            # Ожидание до следующего цикла
            time.sleep(interval)
    
    def _send_to_central_server(self, data: dict):
        """Отправка результата на центральный сервер"""
        if not self.central_server_url:
            logger.debug("🔇 URL центрального сервера не задан")
            return
            
        try:
            response = requests.post(
                f"{self.central_server_url}/api/status",
                json=data,
                timeout=5,
                headers={'Content-Type': 'application/json'}
            )
            
            if response.status_code == 200:
                logger.debug("✅ Данные отправлены на центральный сервер")
            else:
                logger.warning(f"⚠️ Ошибка отправки: HTTP {response.status_code}")
                
        except requests.exceptions.Timeout:
            logger.error("⏰ Таймаут отправки на центральный сервер")
        except requests.exceptions.ConnectionError:
            logger.error("🌐 Нет соединения с центральным сервером")
        except Exception as e:
            logger.error(f"❌ Ошибка отправки: {e}")