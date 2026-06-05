# VisionTrack

VisionTrack - Streamlit-приложение для детекции людей, трекинга и подсчета входов/выходов в ROI-зоне на одном или нескольких видеопотоках. Проект ориентирован на задание `vision-track`: YOLO для `person detection`, `supervision.ByteTrack` для ID-трекинга, CPU/GPU fallback, обработка ошибок источников, артефакты демо и воспроизводимый запуск на Linux, macOS и Windows.

## Что внутри

- `app.py` - Streamlit UI.
- `models/yolo_person_detection.py` - YOLO person detector.
- `utils/multi_stream_tracking_helpers.py` - обработка потоков, FPS/latency, отрисовка детекций.
- `utils/counting_logic.py` - ROI polygon counting.
- `utils/data_loader.py` - видеофайлы, камеры, локальные пути, RTSP/HTTP.
- `scripts/train_transfer_learning.py` - transfer learning YOLO.
- `scripts/export_quantized_model.py` - ONNX INT8 export.
- `scripts/evaluate_performance.py` - расчет реальных метрик.
- `scripts/generate_demo_artifacts.py` - генерация демо PNG/MP4.
- `VisionTrack_Analysis.ipynb` - notebook с workflow анализа.

## Python

Используйте Python 3.10, 3.11 или 3.12.

Python 3.13/3.14 не рекомендуется: PyTorch, Ultralytics и часть OpenCV wheels могут не устанавливаться или не импортироваться. Проект дополнительно фиксирует это в `pyproject.toml` через `requires-python = ">=3.10,<3.13"`, а приложение показывает понятную ошибку при запуске на неподдерживаемой версии.

Проверка:

```bash
python --version
```

## Установка

Linux / macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Если PowerShell блокирует venv:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Запуск

```bash
streamlit run app.py
```

В интерфейсе можно загрузить видеофайлы, указать камеру `0`, вставить локальный путь, HTTP/RTSP stream URL, настроить confidence, IoU, размер кадра, frame skip, FPS UI и ROI.

По умолчанию `YOLO image size` выставлен в `320`. Это более безопасный вариант для CPU и помогает держать 15+ FPS на слабом железе. Если есть GPU или FPS хватает, можно переключить на `480` или `640`.

## ROI и tracking

ROI counting теперь явно зависит от tracking:

- если включен `ROI counting`, tracking принудительно используется, потому что подсчет входов/выходов требует стабильных track IDs;
- если tracker недоступен, приложение рисует ROI, но не делает ложный подсчет;
- `Track memory frames` задает, сколько кадров трекер помнит временно потерянного человека;
- ROI можно выбрать как `Centered rectangle`, `Full frame` или `Custom polygon`;
- custom ROI задается точками `x,y`, по одной точке на строку;
- точки можно писать нормализованно `0..1` или абсолютными пикселями.

Если человек полностью выходит из кадра надолго и потом возвращается, ByteTrack может назначить новый ID. Это ограничение online tracking без person re-identification. Для коротких исчезновений увеличьте `Track memory frames`, например до `120` или `180`.

Пример custom ROI:

```text
0.18,0.18
0.82,0.18
0.82,0.84
0.18,0.84
```

## Метрики

`reports/performance_metrics.json` хранит результаты оценки. Если оценка еще не запускалась, значения могут быть `null`.

Runtime FPS/latency по видео:

```bash
python scripts/evaluate_performance.py --videos reports/demo_results/multi_stream_demo.mp4 --max-frames 100 --imgsz 320
```

Precision/recall/F1 по YOLO validation dataset:

```bash
python scripts/evaluate_performance.py --data data/coco_dataset/data.yaml --videos path/to/test_video.mp4 --imgsz 320
```

Скрипт перезапишет:

```text
reports/performance_metrics.json
```

Если `--data` не передан, detection precision/recall/F1 остаются `null`, потому что без размеченного validation dataset эти метрики не вычисляются.

## Обучение

Минимальный шаблон dataset YAML:

```text
data/coco_dataset/data.yaml
```

Ожидаемая структура:

```text
data/coco_dataset/
  data.yaml
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

В `data/coco_dataset/README.md` есть короткая памятка по формату labels.

Fine-tuning:

```bash
python scripts/train_transfer_learning.py --data data/coco_dataset/data.yaml --epochs 25 --imgsz 640
```

Лучший checkpoint сохраняется в:

```text
models/checkpoints/best.pt
```

Если `best.pt` отсутствует или поврежден, приложение использует fallback `yolov8n.pt`.

## ONNX export

В проекте уже есть deployment artifact:

```text
models/checkpoints/best_quantized.onnx
```

Пересоздать ONNX INT8 export:

```bash
python scripts/export_quantized_model.py
```

## Демо

В проекте есть:

```text
reports/demo_results/roi_counting_example.png
reports/demo_results/multi_stream_demo.mp4
```

Пересоздать демо-артефакты:

```bash
python scripts/generate_demo_artifacts.py
```

Этот скрипт не пишет метрики. Метрики считает только `scripts/evaluate_performance.py`.

## OpenCV

В `requirements.txt` используется `opencv-python-headless`, потому что Streamlit показывает кадры через веб-интерфейс и не требует OpenCV GUI окон.

Если для локальной отладки нужны `cv2.imshow()` и desktop GUI окна, замените пакет в своем venv:

```bash
python -m pip uninstall opencv-python-headless
python -m pip install opencv-python
```

Не устанавливайте `opencv-python` и `opencv-python-headless` одновременно в один venv.

## Проверка

Синтаксис:

```bash
python -m compileall app.py models utils scripts
```

Импорты после установки зависимостей:

```bash
python -c "import torch, supervision, cv2, streamlit, ultralytics; print('ok')"
```

Streamlit:

```bash
streamlit run app.py
```

## Частые проблемы

**`import torch` не работает.** Проверьте Python: нужен 3.10-3.12. На Python 3.14 проект ожидаемо не проходит импортный тест.

**Камера `0` не открывается.** Проверьте, что камера не занята другим приложением и что у терминала/браузера есть разрешение камеры.

**Медленно на CPU.** Оставьте `YOLO image size = 320`, включите `Process every Nth frame`, снизьте `Render width limit` или используйте GPU.

**CUDA не используется.** Стандартный `requirements.txt` подходит для CPU. CUDA-сборку PyTorch часто нужно ставить отдельно под вашу версию драйвера по инструкции PyTorch.
