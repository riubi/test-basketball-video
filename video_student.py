"""Чтение видео и анализ движения. Здесь нет обучения или разметки игроков."""

import cv2
import numpy as np


def read_frames(path, stride=2, width=640, max_frames=None):
    """Последовательно читать видео, не загружая его целиком в память.

    Аргументы:
        path (str | Path): путь к видео.
        stride (int): выдавать каждый stride-й исходный кадр, начиная с 0.
        width (int): ширина результата; высоту менять пропорционально.
        max_frames (int | None): предел числа выданных кадров.

    Генерирует:
        dict: frame — исходный номер; time_s = frame / исходный FPS;
            image — уменьшенный BGR-кадр uint8 [H, W, 3].

    Используйте cv2.VideoCapture. Для недоступного видео и неположительных
    параметров вызывайте ValueError. Освобождайте видео в finally, в том
    числе если вызывающий код завершил генератор через close().
    """
    if stride < 1 or width < 1 or (max_frames is not None and max_frames < 1):
        raise ValueError("stride, width и max_frames должны быть положительными")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not fps > 0:
            raise ValueError(f"Не удалось открыть видео {path}")
        frame = 0
        count = 0
        while max_frames is None or count < max_frames:
            if not cap.grab():
                break
            if frame % stride == 0:
                ok, image = cap.retrieve()
                if not ok:
                    break
                h, w = image.shape[:2]
                height = int(round(h * width / w))
                if (w, h) != (width, height):
                    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                yield dict(frame=frame, time_s=frame / fps, image=image)
                count += 1
            frame += 1
    finally:
        cap.release()


def motion_mask(previous, current, threshold=25, min_area=25):
    """Выделить изменившиеся пиксели между двумя кадрами.

    Аргументы:
        previous, current (np.ndarray): BGR-кадры одинаковой формы.
        threshold (int): порог абсолютной разности яркости, от 0 до 255.
        min_area (int): минимальная площадь связной области в пикселях.

    Возвращает:
        np.ndarray: маска uint8 [H, W] со значениями 0 и 255.

    Переведите кадры в grayscale, примените absdiff и порог > threshold.
    Удалите области с площадью < min_area (связность 8). Кадры не меняйте.
    """
    a = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    mask = (cv2.absdiff(a, b) > threshold).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def dense_flow(previous, current):
    """Рассчитать плотный оптический поток между двумя кадрами.

    Аргументы:
        previous, current (np.ndarray): BGR-кадры одинаковой формы.

    Возвращает:
        np.ndarray: float32 [H, W, 2], смещение dx, dy в пикселях за шаг.

    Используйте cv2.calcOpticalFlowFarneback по grayscale. Параметры можно
    выбрать самостоятельно; единица результата — не метры в секунду.
    """
    a = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        a, b, None, pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    return flow.astype(np.float32)


def summarize_motion(mask, flow, delta_s):
    """Перевести смещения в скорость и кратко описать движение кадра.

    Аргументы:
        mask (np.ndarray): маска [H, W], ненулевые пиксели считаются движущимися.
        flow (np.ndarray): смещения [H, W, 2] в пикселях за шаг.
        delta_s (float): положительное время между кадрами, в секундах.

    Возвращает:
        dict: moving_fraction — доля ненулевой маски; median_speed_px_s —
            медиана нормы flow / delta_s только по ненулевой маске.
            Если маска пуста, оба значения равны 0.

    При неверных формах, NaN/Inf или неположительном delta_s — ValueError.
    """
    mask = np.asarray(mask)
    flow = np.asarray(flow, dtype=np.float64)
    if mask.ndim != 2 or flow.shape != mask.shape + (2,):
        raise ValueError("Ожидаются mask [H, W] и flow [H, W, 2]")
    if not np.isfinite(flow).all() or not np.isfinite(mask).all():
        raise ValueError("NaN/Inf во входных данных")
    if not np.isfinite(delta_s) or delta_s <= 0:
        raise ValueError("delta_s должно быть положительным")
    moving = mask != 0
    if not moving.any():
        return dict(moving_fraction=0.0, median_speed_px_s=0.0)
    speed = np.linalg.norm(flow[moving], axis=-1) / delta_s
    return dict(
        moving_fraction=float(moving.mean()),
        median_speed_px_s=float(np.median(speed)),
    )
