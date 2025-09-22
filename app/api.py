from flask import Flask, request, jsonify
from flask_cors import CORS
from loguru import logger
import threading
import time
from datetime import datetime

from .camera import Camera
from .model_handler import PortraitModel

class DetectionService:
    def __init__(self, model_path: str, camera_id: int = 0):
        self.model = PortraitModel(model_path)
        self.camera = Camera(camera_id)
        self.latest_result = None
        self.processing = False
        self.is_running = False
        self.thread = None
        
    def start_periodic_detection(self, interval: float = 5.0):
        """Запуск периодического обнаружения"""
        if self.is_running:
            logger.warning("Сервис уже запущен")
            return False
            
        if not self.camera.initialize():
            logger.error("Не удалось инициализировать камеру")
            return False
            
        if not self.model.load_model():
            logger.error("Не удалось загрузить модель")
            return False
            
        self.is_running = True
        self.thread = threading.Thread(
            target=self._detection_loop, 
            args=(interval,),
            daemon=True
        )
        self.thread.start()
        logger.info(f"Сервис обнаружения запущен (интервал: {interval}с)")
        return True
    
    def _detection_loop(self, interval: float):
        """Цикл обнаружения"""
        while self.is_running:
            try:
                if not self.processing:
                    self.processing = True
                    frame = self.camera.capture_frame()
                    if frame is not None:
                        result = self.model.predict(frame)
                        result['timestamp'] = datetime.now().isoformat()
                        self.latest_result = result
                        
                        # Логирование результата
                        if 'error' not in result:
                            logger.info(
                                f"Обнаружение: {result['class_name']} "
                                f"(confidence: {result['confidence']:.3f})"
                            )
                        else:
                            logger.error(f"Ошибка обнаружения: {result['error']}")
                    
                    self.processing = False
                
                time.sleep(interval)
                
            except Exception as e:
                logger.error(f"Ошибка в цикле обнаружения: {e}")
                self.processing = False
                time.sleep(interval)
    
    def get_status(self) -> dict:
        """Получить статус сервиса"""
        return {
            "is_running": self.is_running,
            "processing": self.processing,
            "latest_result": self.latest_result,
            "camera_initialized": self.camera.is_initialized,
            "model_loaded": self.model.is_loaded
        }
    
    def stop_service(self):
        """Остановка сервиса"""
        self.is_running = False
        self.camera.release()
        logger.info("Сервис остановлен")

# Создание Flask приложения
app = Flask(__name__)
CORS(app)

# Глобальный экземпляр сервиса
service = None

@app.route('/api/status', methods=['GET'])
def get_status():
    """Получить статус сервиса"""
    if service is None:
        return jsonify({"error": "Сервис не инициализирован"}), 500
    return jsonify(service.get_status())

@app.route('/api/detect', methods=['GET'])
def detect_now():
    """Немедленное обнаружение (однократное)"""
    if service is None or not service.camera.is_initialized:
        return jsonify({"error": "Сервис не готов"}), 500
        
    frame = service.camera.capture_frame()
    if frame is None:
        return jsonify({"error": "Не удалось захватить кадр"}), 500
        
    result = service.model.predict(frame)
    result['timestamp'] = datetime.now().isoformat()
    
    logger.info(f"Однократное обнаружение: {result}")
    return jsonify(result)

@app.route('/api/start', methods=['POST'])
def start_service():
    """Запуск периодического обнаружения"""
    global service
    if service is None:
        return jsonify({"error": "Сервис не инициализирован"}), 500
        
    interval = request.json.get('interval', 5.0) if request.json else 5.0
    if service.start_periodic_detection(interval):
        return jsonify({"status": "started", "interval": interval})
    else:
        return jsonify({"error": "Не удалось запустить сервис"}), 500

@app.route('/api/stop', methods=['POST'])
def stop_service():
    """Остановка сервиса"""
    global service
    if service is not None:
        service.stop_service()
        return jsonify({"status": "stopped"})
    return jsonify({"error": "Сервис не запущен"}), 400

@app.route('/api/latest', methods=['GET'])
def get_latest_result():
    """Получить последний результат"""
    if service is None or service.latest_result is None:
        return jsonify({"error": "Нет доступных результатов"}), 404
    return jsonify(service.latest_result)

def init_service(model_path: str, camera_id: int = 0):
    """Инициализация сервиса"""
    global service
    service = DetectionService(model_path, camera_id)
    return service

if __name__ == "__main__":
    # Для тестирования API отдельно
    init_service("model/final_model (1).pth")
    app.run(host='0.0.0.0', port=5000, debug=True)