"""Часть 2: сравните признаки внешности и подключите DeepSORT.

Реализуйте три функции. Загрузка данных, метрики и видео уже готовы.
После базового запуска исследуйте ошибки и проверьте своё улучшение.
"""

import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from players.people_metrics import iou


def _matrix(x, name):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"{name}: ожидается матрица [N, D]")
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: NaN или Inf")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if (norm == 0).any():
        raise ValueError(f"{name}: нулевой вектор")
    return x / norm


def _grid_step(frames):
    frames = np.asarray(frames)
    return int(frames[1] - frames[0]) if len(frames) > 1 else 2


def cosine_distances(queries, gallery):
    """Вычислить косинусные расстояния между запросами и образцами.

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки известных образцов [G, D].

    Возвращает:
        np.ndarray: расстояния [Q, G] от 0 до 2; меньше — больше сходство.

    Нормализуйте векторы, не меняя входные массивы. Нулевой вектор,
    NaN/Inf или неверная размерность должны вызывать ValueError.
    Пустые Q и G допустимы: сохраните форму результата [Q, G].
    """
    q = _matrix(queries, "queries")
    g = _matrix(gallery, "gallery")
    if q.shape[1] != g.shape[1]:
        raise ValueError("Разная размерность признаков")
    return np.clip(1.0 - q @ g.T, 0.0, 2.0)


def identify_people(queries, gallery, gallery_ids, threshold=0.3):
    """Найти ближайший известный образец или ответить «неизвестно».

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки образцов [G, D].
        gallery_ids (np.ndarray): целочисленные ID образцов [G].
        threshold (float): наибольшее допустимое расстояние.

    Возвращает:
        np.ndarray: целочисленные ID [Q]. Если ближайшее расстояние больше
            threshold или gallery пуста, верните -1 для этого запроса.

    Используйте cosine_distances. При равных расстояниях выбирайте
    первый образец. Правильные ID запросов этой функции неизвестны.
    """
    dist = cosine_distances(queries, gallery)
    result = np.full(len(dist), -1, dtype=int)
    if dist.shape[1] == 0:
        return result
    best = dist.argmin(axis=1)
    ok = dist[np.arange(len(dist)), best] <= threshold
    result[ok] = np.asarray(gallery_ids, dtype=int)[best[ok]]
    return result


def track_with_deepsort(data, fps, max_age_s=1.0, cosine_threshold=0.3, max_predicted_steps=1):
    """Сопроводить людей по готовым детекциям и признакам внешности.

    Аргументы:
        data (dict): frames — все шаги; det_frame — кадр каждой детекции;
            bbox [N, 4] — рамки xyxy; confidence [N] — уверенность;
            embeddings [N, 512] — признаки внешности.
        fps (float): частота исходного видео, до прореживания кадров.
        max_age_s (float): время ожидания трека без наблюдений, в секундах.
        cosine_threshold (float): порог сопоставления по внешности.

    Возвращает:
        list[dict]: по одному элементу {frame, time_s, tracks} на шаг.
            Трек: track_id, bbox, confirmed, observed, missed_steps, detection_index.

    max_predicted_steps (int | None): моё улучшение. Сколько шагов без
        детекции ещё выдавать прогноз рамки; дальше bbox=None, но трек живёт
        и может снова получить детекцию. None - исходный вариант без отсечки,
        1 выбрано на development (analysis/people_improvement.py).

    Используйте библиотеку deep-sort-realtime с внешними признаками.
    Выполняйте predict/update и на пустых шагах. Шаг кадров получите
    из frames (для единственного кадра примите 2). Время ожидания
    в шагах: ceil(max_age_s * fps / шаг). Разметка в data не передаётся.
    """
    from deep_sort_realtime.deepsort_tracker import DeepSort

    frames = np.asarray(data["frames"])
    stride = _grid_step(frames)
    tracker = DeepSort(
        max_iou_distance=0.7,
        max_age=math.ceil(max_age_s * fps / stride),
        n_init=3,
        max_cosine_distance=cosine_threshold,
        nn_budget=50,
        embedder=None,
    )
    det_frame = np.asarray(data["det_frame"])
    bbox = np.asarray(data["bbox"], dtype=float)
    conf = np.asarray(data["confidence"], dtype=float)
    emb = np.asarray(data["embeddings"], dtype=float)
    rows = []
    for f in frames:
        idx = np.flatnonzero(det_frame == f)
        # библиотека сама убирает нулевые рамки, но не их embeds и others
        idx = [i for i in idx if bbox[i, 2] > bbox[i, 0] and bbox[i, 3] > bbox[i, 1]]
        raw = [
            ([bbox[i, 0], bbox[i, 1], bbox[i, 2] - bbox[i, 0], bbox[i, 3] - bbox[i, 1]], conf[i], "person")
            for i in idx
        ]
        tracks = tracker.update_tracks(raw, embeds=[emb[i] for i in idx], others=[int(i) for i in idx])
        out = []
        for t in tracks:
            observed = t.time_since_update == 0 and t.others is not None
            if observed:
                index = int(t.others)
                box = [float(v) for v in bbox[index]]
            else:
                index = None
                box = [float(v) for v in t.to_ltrb()]
                if box[2] <= box[0] or box[3] <= box[1] or not np.isfinite(box).all():
                    box = None
                elif max_predicted_steps is not None and t.time_since_update > max_predicted_steps:
                    box = None
            out.append(dict(
                track_id=str(t.track_id),
                bbox=box,
                confirmed=bool(t.is_confirmed()),
                observed=bool(observed),
                missed_steps=int(t.time_since_update),
                detection_index=index,
            ))
        rows.append(dict(frame=int(f), time_s=float(f / fps), tracks=out))
    return rows


def track_with_iou(data, fps, max_age_s=0.5, iou_threshold=0.3):
    """Реализовать простой трекер без признаков внешности и фильтра Калмана.

    Аргументы:
        data (dict): тот же формат детекций, что у track_with_deepsort.
        fps (float): частота исходного видео.
        max_age_s (float): срок хранения трека после последней детекции.
        iou_threshold (float): минимальное IoU для допустимого сопоставления.

    Возвращает:
        list[dict]: тот же формат кадров и треков, что у DeepSORT.

    Сопоставляйте последние рамки и текущие детекции один-к-одному по IoU.
    Можно использовать жадный выбор или scipy.linear_sum_assignment.
    Несопоставленная детекция создаёт новый ID. Просроченный трек удаляется
    до сопоставления; номера не переиспользуются. Пока трек ждёт наблюдения,
    сохраняйте последнюю рамку и observed=False. Все треки confirmed=True
    с создания. Признаки embeddings не используйте. IoU можно взять из
    players/people_metrics.py. Обработайте также пустые шаги и пустое видео.
    """
    frames = np.asarray(data["frames"])
    det_frame = np.asarray(data["det_frame"])
    bbox = np.asarray(data["bbox"], dtype=float)
    max_age = max_age_s * fps
    tracks = []  # [id, последняя рамка, кадр последнего наблюдения]
    next_id = 1
    rows = []
    for f in frames:
        tracks = [t for t in tracks if f - t[2] <= max_age + 1e-9]
        idx = np.flatnonzero(det_frame == f)
        matched = {}
        if tracks and len(idx):
            overlap = iou([t[1] for t in tracks], bbox[idx])
            r, c = linear_sum_assignment(-overlap)
            for a, b in zip(r, c):
                if overlap[a, b] >= iou_threshold:
                    matched[a] = idx[b]
        out = []
        for k, t in enumerate(tracks):
            if k in matched:
                t[1], t[2] = bbox[matched[k]].copy(), f
            out.append(dict(
                track_id=str(t[0]),
                bbox=[float(v) for v in t[1]],
                confirmed=True,
                observed=k in matched,
                missed_steps=0 if k in matched else int(round((f - t[2]) / _grid_step(frames))),
                detection_index=int(matched[k]) if k in matched else None,
            ))
        used = set(matched.values())
        for i in idx:
            if i in used:
                continue
            tracks.append([next_id, bbox[i].copy(), f])
            out.append(dict(track_id=str(next_id), bbox=[float(v) for v in bbox[i]], confirmed=True,
                            observed=True, missed_steps=0, detection_index=int(i)))
            next_id += 1
        rows.append(dict(frame=int(f), time_s=float(f / fps), tracks=out))
    return rows


def player_statistics(rows, fps, image_size, grid_size=(12, 8)):
    """Рассчитать движение и карту посещений отдельно для каждого ID.

    Аргументы:
        rows (list[dict]): полная последовательность выходов трекера.
        fps (float): частота обработанных шагов (частота кеша, не исходника).
        image_size (tuple): ширина и высота исходного кадра в пикселях.
        grid_size (tuple): число столбцов и строк тепловой карты.

    Возвращает:
        dict: ключ — строковый ID; значение — словарь с observed_frames,
            observed_time_s, distance_px, mean_speed_px_s, max_speed_px_s
            и heatmap — список строк счётчиков посещений [строки, столбцы].

    Учитывайте только confirmed=True, observed=True и bbox не None.
    Положение — середина нижней стороны bbox. Время наблюдения равно
    observed_frames / fps. Путь и скорости считайте только между соседними
    шагами с наблюдением того же ID: через пропуски не соединяйте.
    Средняя скорость = суммарный путь / время этих соседних интервалов;
    без интервалов скорость 0. Для карты ограничьте точку границами кадра.
    Это статистика в плоскости изображения, не физические метры на площадке.
    """
    width, height = image_size
    cols, nrows = grid_size
    stats = {}
    last = {}
    for k, row in enumerate(rows):
        for t in row["tracks"]:
            if not (t["confirmed"] and t["observed"] and t["bbox"] is not None):
                continue
            key = str(t["track_id"])
            x1, y1, x2, y2 = map(float, t["bbox"])
            point = np.array([(x1 + x2) / 2, y2])
            item = stats.setdefault(key, dict(
                observed_frames=0, distance_px=0.0, pair_time_s=0.0, max_speed_px_s=0.0,
                heatmap=np.zeros((nrows, cols), dtype=int),
            ))
            item["observed_frames"] += 1
            px = min(max(point[0], 0.0), width)
            py = min(max(point[1], 0.0), height)
            item["heatmap"][min(int(py / height * nrows), nrows - 1), min(int(px / width * cols), cols - 1)] += 1
            prev = last.get(key)
            if prev is not None and prev[0] == k - 1:
                dt = float(row["time_s"]) - prev[2]
                if dt <= 0:
                    dt = 1.0 / fps
                step = float(np.linalg.norm(point - prev[1]))
                item["distance_px"] += step
                item["pair_time_s"] += dt
                item["max_speed_px_s"] = max(item["max_speed_px_s"], step / dt)
            last[key] = (k, point, float(row["time_s"]))
    result = {}
    for key, item in stats.items():
        result[key] = dict(
            observed_frames=item["observed_frames"],
            observed_time_s=item["observed_frames"] / fps,
            distance_px=item["distance_px"],
            mean_speed_px_s=item["distance_px"] / item["pair_time_s"] if item["pair_time_s"] > 0 else 0.0,
            max_speed_px_s=item["max_speed_px_s"],
            heatmap=item["heatmap"].tolist(),
        )
    return result
