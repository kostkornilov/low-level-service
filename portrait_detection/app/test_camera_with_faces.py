import cv2
import time
import numpy as np
from datetime import datetime
import sys
import os

# Добавляем путь к проекту для импорта модулей
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.model_handler import PortraitModel

def test_camera_with_portrait_detection(camera_id=0, model_path="app/model/final_model (1).pth"):
    """
    Тест камеры с обнаружением портретов с помощью вашей обученной модели
    """
    print("🔍 Загрузка модели портретов...")
    
    # Инициализация модели
    model = PortraitModel(model_path)
    if not model.load_model():
        print("❌ Не удалось загрузить модель")
        return False
    
    print("✅ Модель загружена успешно!")
    
    # Инициализация камеры
    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("❌ Камера недоступна")
        return False
    
    print("✅ Камера запущена с обнаружением портретов")
    print("🎮 Управление:")
    print("  'q' - выход")
    print("  's' - сохранить кадр")
    print("  'p' - сохранить кадр с предсказанием")
    print("  'i' - показать/скрыть детальную информацию")
    print("  'd' - включить/выключить отладочную информацию")
    
    frame_count = 0
    portrait_count = 0
    total_confidence = 0.0
    show_detailed_info = True
    show_debug_info = False
    start_time = time.time()
    
    # Цвета для отображения
    PORTRAIT_COLOR = (0, 255, 0)    # Зеленый для портретов
    OTHER_COLOR = (0, 0, 255)       # Красный для других изображений
    TEXT_COLOR = (255, 255, 255)    # Белый для текста
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Ошибка чтения кадра")
                break
            
            frame_count += 1
            
            # Копия для отображения (оригинал для обработки)
            display_frame = frame.copy()
            height, width = frame.shape[:2]
            
            # Предсказание с помощью модели
            result = model.predict(frame)
            
            # Обработка результата
            if 'error' in result:
                status_text = f"Ошибка: {result['error']}"
                border_color = (0, 0, 255)  # Красный при ошибке
                is_portrait = False
                confidence = 0.0
            else:
                is_portrait = result['is_portrait']
                confidence = result['confidence']
                class_name = result['class_name']
                
                if is_portrait:
                    portrait_count += 1
                    total_confidence += confidence
                    status_text = f"🎨 ПОРТРЕТ ({confidence:.3f})"
                    border_color = PORTRAIT_COLOR
                else:
                    status_text = f"🚫 НЕ портрет ({confidence:.3f})"
                    border_color = OTHER_COLOR
            
            # Расчет FPS
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            
            # Рисование рамки вокруг всего изображения
            cv2.rectangle(display_frame, (0, 0), (width-1, height-1), border_color, 3)
            
            # Основная информация
            cv2.putText(display_frame, status_text, 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, border_color, 2)
            
            cv2.putText(display_frame, f"FPS: {fps:.1f}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)
            
            cv2.putText(display_frame, f"Кадр: {frame_count}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)
            
            # Детальная информация (если включена)
            if show_detailed_info and 'error' not in result:
                y_offset = 120
                info_lines = [
                    f"Класс: {result['class_name']}",
                    f"Уверенность: {result['confidence']:.3f}",
                    f"ID класса: {result['class_id']}",
                    f"Портретов: {portrait_count}/{frame_count}",
                ]
                
                for line in info_lines:
                    cv2.putText(display_frame, line, 
                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
                    y_offset += 25
            
            # Отладочная информация (если включена)
            if show_debug_info and 'probabilities' in result:
                y_offset = height - 80
                debug_lines = [
                    f"P(other): {result['probabilities']['other']:.3f}",
                    f"P(portrait): {result['probabilities']['portrait']:.3f}",
                ]
                
                for line in debug_lines:
                    cv2.putText(display_frame, line, 
                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                    y_offset += 20
            
            # Инструкция
            cv2.putText(display_frame, "Press 'q' to quit", 
                       (width-200, height-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
            
            # Отображение кадра
            cv2.imshow('Portrait Detection - Your Trained Model', display_frame)
            
            # Обработка клавиш
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Сохранение обычного кадра
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f'camera_frame_{timestamp}.jpg'
                cv2.imwrite(filename, frame)
                print(f"📸 Кадр сохранен как {filename}")
            elif key == ord('p'):
                # Сохранение кадра с предсказанием
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                status = "portrait" if is_portrait else "other"
                filename = f'prediction_{status}_{timestamp}_{confidence:.3f}.jpg'
                cv2.imwrite(filename, display_frame)
                print(f"🎨 Кадр с предсказанием сохранен как {filename}")
            elif key == ord('i'):
                # Переключение детальной информации
                show_detailed_info = not show_detailed_info
                print(f"ℹ️  Детальная информация: {'ВКЛ' if show_detailed_info else 'ВЫКЛ'}")
            elif key == ord('d'):
                # Переключение отладочной информации
                show_debug_info = not show_debug_info
                print(f"🐛 Отладочная информация: {'ВКЛ' if show_debug_info else 'ВЫКЛ'}")
    
    except KeyboardInterrupt:
        print("\n⏹️  Прервано пользователем")
    
    finally:
        # Освобождение ресурсов
        cap.release()
        cv2.destroyAllWindows()
        
        # Вывод статистики
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        avg_confidence = total_confidence / portrait_count if portrait_count > 0 else 0
        
        print(f"\n📊 Статистика обнаружения портретов:")
        print(f"   Всего кадров: {frame_count}")
        print(f"   Обнаружено портретов: {portrait_count}")
        print(f"   Процент портретов: {(portrait_count/frame_count*100):.1f}%")
        print(f"   Средняя уверенность портретов: {avg_confidence:.3f}")
        print(f"   Общее время: {total_time:.1f} сек")
        print(f"   Средний FPS: {avg_fps:.1f}")
        
        # Сохранение финальной статистики
        stats = {
            'total_frames': frame_count,
            'portraits_detected': portrait_count,
            'portrait_percentage': (portrait_count/frame_count*100) if frame_count > 0 else 0,
            'average_confidence': avg_confidence,
            'total_time_seconds': total_time,
            'average_fps': avg_fps,
            'timestamp': datetime.now().isoformat()
        }
        
        # Сохранение статистики в файл
        with open('portrait_detection_stats.json', 'w') as f:
            import json
            json.dump(stats, f, indent=2)
        print("📊 Статистика сохранена в portrait_detection_stats.json")
    
    return True

def test_multiple_cameras():
    """
    Тестирование нескольких камер с вашей моделью
    """
    print("🔍 Поиск доступных камер для теста модели...")
    
    for camera_id in range(0, 3):
        print(f"\n{'='*50}")
        print(f"📹 Тестируем камеру {camera_id} с вашей моделью")
        print(f"{'='*50}")
        
        # Быстрая проверка доступности камеры
        cap = cv2.VideoCapture(camera_id)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                print(f"✅ Камера {camera_id} доступна")
                choice = input("   Запустить тест с этой камерой? (y/n): ").lower()
                if choice == 'y':
                    test_camera_with_portrait_detection(camera_id)
                    break
            else:
                print(f"⚠️  Камера {camera_id} открывается, но не возвращает кадры")
        else:
            print(f"❌ Камера {camera_id} недоступна")

if __name__ == "__main__":
    print("🎨 Тестер обнаружения портретов с вашей обученной моделью")
    print("💾 Модель: final_model (1).pth")
    print("📷 Проверка работы камеры и модели\n")
    
    # Проверка существования модели
    model_path = "app/model/final_model (1).pth"
    if not os.path.exists(model_path):
        print(f"❌ Файл модели не найден: {model_path}")
        print("💡 Убедитесь, что модель находится в папке model/")
        exit(1)
    
    # Выбор режима тестирования
    print("Выберите режим тестирования:")
    print("1 - Тест конкретной камеры (по умолчанию 0)")
    print("2 - Поиск и тест всех доступных камер")
    
    choice = input("Ваш выбор (1/2): ").strip()
    
    if choice == "2":
        test_multiple_cameras()
    else:
        camera_id = input("Введите ID камеры (по умолчанию 0): ").strip()
        camera_id = int(camera_id) if camera_id.isdigit() else 0
        test_camera_with_portrait_detection(camera_id)