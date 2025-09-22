#!/usr/bin/env python3
"""
Главный файл сервиса обнаружения портретов
"""

import argparse
from loguru import logger
import sys
import signal
import time
from pathlib import Path

from app.api import init_service, app

def setup_logging():
    """Настройка логирования"""
    logger.remove()
    logger.add(
        "logs/service.log",
        rotation="10 MB",
        retention="10 days",
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"
    )
    logger.add(
        sys.stdout,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}"
    )

def signal_handler(signum, frame):
    """Обработчик сигналов для graceful shutdown"""
    logger.info("Получен сигнал завершения...")
    sys.exit(0)

def main():
    parser = argparse.ArgumentParser(description='Сервис обнаружения портретов')
    parser.add_argument('--model', default='model/final_model (1).pth', 
                       help='Путь к файлу модели')
    parser.add_argument('--camera', type=int, default=0, 
                       help='ID камеры (по умолчанию 0)')
    parser.add_argument('--interval', type=float, default=5.0,
                       help='Интервал обнаружения в секундах')
    parser.add_argument('--port', type=int, default=5000,
                       help='Порт для API сервера')
    parser.add_argument('--host', default='0.0.0.0',
                       help='Хост для API сервера')
    parser.add_argument('--no-auto-start', action='store_true',
                       help='Не запускать автоматически периодическое обнаружение')
    
    args = parser.parse_args()
    
    # Настройка логирования
    setup_logging()
    
    # Создание папки для логов
    Path("logs").mkdir(exist_ok=True)
    
    # Обработка сигналов
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    logger.info("Запуск сервиса обнаружения портретов...")
    logger.info(f"Модель: {args.model}")
    logger.info(f"Камера: {args.camera}")
    logger.info(f"Интервал: {args.interval}с")
    
    # Инициализация сервиса
    service = init_service(args.model, args.camera)
    
    # Автозапуск периодического обнаружения
    if not args.no_auto_start:
        if service.start_periodic_detection(args.interval):
            logger.info("Периодическое обнаружение запущено")
        else:
            logger.error("Не удалось запустить периодическое обнаружение")
    
    # Запуск API сервера
    logger.info(f"API сервер запущен на {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)

if __name__ == "__main__":
    main()