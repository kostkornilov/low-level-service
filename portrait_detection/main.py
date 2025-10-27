import requests
import threading
import time
from datetime import datetime
from loguru import logger
from app.camera import Camera 
from app.model_handler import PortraitModel


class DetectionService:
    def __init__(self, model_path: str, camera_id: int = 0, central_server_url: str = None):
        self.model = PortraitModel(model_path)
        self.camera = Camera(camera_id)
        self.central_server_url = central_server_url
        self.is_running = False
        self.thread = None
        
    def start_detection(self, interval: float = 5.0):
        """Запуск периодического обнаружения"""
        if self.is_running:
            logger.warning("Обнаружение уже запущено")
            return
            
        if not self.camera.initialize():
            logger.error("Не удалось инициализировать камеру")
            return
            
        self.is_running = True
        self.thread = threading.Thread(target=self._detection_loop, args=(interval,))
        self.thread.daemon = True
        self.thread.start()
        
        logger.info(f"🚀 Запущено обнаружение портретов (интервал: {interval}s)")
        
    def stop_detection(self):
        """Остановка обнаружения"""
        self.is_running = False
        if self.thread:
            self.thread.join()
        self.camera.release()
        logger.info("⏹️ Обнаружение остановлено")
        
    def _detection_loop(self, interval: float):
        """Основной цикл обнаружения"""
        while self.is_running:
            try:
                # Захватываем кадр
                frame = self.camera.capture_frame()
                if frame is None:
                    logger.warning("Не удалось захватить кадр")
                    time.sleep(interval)
                    continue
                
                # Предсказание
                result = self.model.predict(frame)
                result['timestamp'] = datetime.now().isoformat()
                result['camera_id'] = self.camera.camera_id
                
                # Отправка на центральный сервер
                self._send_to_central_server(result)
                
                # Логирование локально
                logger.info(
                    f"🔍 Обнаружение: {result.get('class_name', 'unknown')} "
                    f"(уверенность: {result.get('confidence', 0):.3f})"
                )
                
            except Exception as e:
                logger.error(f"❌ Ошибка в цикле обнаружения: {e}")
            
            time.sleep(interval)
    
    def _send_to_central_server(self, result: dict):
        """Отправка результата на центральный сервер"""
        if not self.central_server_url:
            return
            
        try:
            response = requests.post(
                f"{self.central_server_url}/api/status",
                json=result,
                timeout=5
            )
            
            if response.status_code == 200:
                logger.debug("✅ Данные отправлены на центральный сервер")
            else:
                logger.warning(f"⚠️ Ошибка отправки: {response.status_code}")
                
        except requests.exceptions.Timeout:
            logger.error("⏰ Таймаут отправки на центральный сервер")
        except Exception as e:
            logger.error(f"❌ Ошибка отправки: {e}")

def main():
    """Основная функция запуска"""
    logger.info("🎯 Запуск сервиса обнаружения портретов")
    
    # Настройки
    MODEL_PATH = "app/model/final_model (1).pth"
    CAMERA_ID = 0
    CENTRAL_SERVER_URL = " http://45.67.32.61:7000"  # URL центрального сервера
    DETECTION_INTERVAL = 3.0  # секунды
    
    # Создание сервиса
    service = DetectionService(
        model_path=MODEL_PATH,
        camera_id=CAMERA_ID,
        central_server_url=CENTRAL_SERVER_URL
    )
    
    try:
        # Запуск обнаружения
        service.start_detection(interval=DETECTION_INTERVAL)
        
        logger.info("⌨️ Нажмите Ctrl+C для остановки")
        
        # Ожидание
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        logger.info("🛑 Получен сигнал остановки")
    finally:
        service.stop_detection()
        logger.info("👋 Сервис остановлен")

if __name__ == "__main__":
    main()