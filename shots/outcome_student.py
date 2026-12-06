"""Часть 1: реализуйте функции для мяча, бросков и обучения модели.

Начните с track_ball и find_candidates, затем перейдите к обучению.
Загрузка данных, сохранение весов, оценка и видео уже готовы.
"""

import copy
import numpy as np
import torch
from torch import nn

# всё в ширинах кольца w
BALL_INIT_CONF = 0.3
BALL_MIN_CONF = 0.1
BALL_ACCEL = 30.0
BALL_MEAS_STD = 0.08
BALL_GATE = 16.0
BALL_MAX_GAP_S = 0.5
BALL_REINIT_STEPS = 3
FORECAST_S = 0.2


class FrameBaseline(nn.Module):
    """Готовый пример: модель исхода по последнему кадру окна."""

    def __init__(self):
        """Создать небольшую сеть: 70 признаков -> 32 числа -> один logit."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(70, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        """Преобразовать тензор [пачка, время, 70] в logits [пачка]."""
        last_frame = features[:, -1]
        return self.net(last_frame).squeeze(-1)


class TemporalOutcomeModel(nn.Module):
    """Модель исхода броска: последний кадр, среднее или GRU."""

    def __init__(self, kind="gru"):
        """Создать слои выбранной модели.

        Аргументы:
            kind (str): "last", "mean" или "gru". Для "last" можно
                использовать готовый FrameBaseline.
        """
        super().__init__()
        if kind not in ("last", "mean", "gru"):
            raise ValueError(f"Неизвестная модель {kind}")
        self.kind = kind
        if kind == "last":
            self.base = FrameBaseline()
            return
        self.proj = nn.Sequential(nn.Linear(70, 32), nn.ReLU())
        if kind == "gru":
            self.gru = nn.GRU(32, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, features):
        """Вычислить исход для каждого окна.

        Аргументы:
            features (torch.Tensor): окна [пачка, время, 70].

        Возвращает:
            torch.Tensor: logits [пачка], без sigmoid.
        """
        if self.kind == "last":
            return self.base(features)
        h = self.proj(features)
        if self.kind == "mean":
            return self.head(h.mean(dim=1)).squeeze(-1)
        _, hidden = self.gru(h)
        return self.head(hidden[-1]).squeeze(-1)


def build_training_windows(features, time_s, attempts, length):
    """Собрать окна с известными исходами для обучения.

    Аргументы:
        features (np.ndarray): признаки [кадры, признаки], уже нормализованы.
        time_s (np.ndarray): время каждого шага в секундах.
        attempts (list[dict]): попытки с reference_time_s и outcome.
        length (int): число шагов в окне.

    Возвращает:
        tuple: X [окна, length, признаки] и y [окна], оба float32.
            made = 1, missed = 0; uncertain пропускается.

    Концы окон: range(length - 1, len(features), 2). Конец должен попасть
    в интервал [reference_time_s + 0.8, reference_time_s + 1.8].
    Если примеров нет, верните пустые массивы с теми же размерностями.
    """
    features = np.asarray(features, dtype=np.float32)
    time_s = np.asarray(time_s, dtype=float)
    labels = [(a["reference_time_s"], 1.0 if a["outcome"] == "made" else 0.0)
              for a in attempts if a["outcome"] in ("made", "missed")]
    X, y = [], []
    for end in range(length - 1, len(features), 2):
        for ref, label in labels:
            if ref + 0.8 <= time_s[end] <= ref + 1.8:
                X.append(features[end - length + 1:end + 1])
                y.append(label)
                break
    if not X:
        return (np.zeros((0, length, features.shape[1]), np.float32), np.zeros(0, np.float32))
    return np.stack(X).astype(np.float32), np.asarray(y, np.float32)


def train_model(model, train_data, validation_data, config):
    """Обучить переданную модель на CPU и восстановить её лучшие веса.

    Аргументы:
        model (nn.Module): модель, которую нужно обучить.
        train_data (tuple): обучающие массивы (X, y).
        validation_data (tuple): проверочные массивы (X, y).
        config (dict): epochs - число эпох, lr - шаг обучения, seed.

    Возвращает:
        dict: curve - список {epoch, train_loss, validation_brier};
            best_epoch - номер лучшей эпохи, начиная с 1.

    Используйте BCEWithLogitsLoss. Лучшие веса выбирайте по минимальному
    validation Brier. Сохранять файлы здесь не нужно: это делает runner.
    """
    seed = int(config.get("seed", 17))
    epochs = int(config.get("epochs", 120))
    patience = int(config.get("patience", 20))
    batch = int(config.get("batch_size", 64))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model.to("cpu")
    tx = torch.as_tensor(np.asarray(train_data[0]), dtype=torch.float32)
    ty = torch.as_tensor(np.asarray(train_data[1]), dtype=torch.float32)
    vx = torch.as_tensor(np.asarray(validation_data[0]), dtype=torch.float32)
    vy = torch.as_tensor(np.asarray(validation_data[1]), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=float(config.get("lr", 1e-3)),
                            weight_decay=float(config.get("weight_decay", 0.01)))
    loss_fn = nn.BCEWithLogitsLoss()
    curve = []
    best = (float("inf"), 0, copy.deepcopy(model.state_dict()))
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(tx), generator=gen)
        total = 0.0
        for i in range(0, len(tx), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(tx[idx]), ty[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            brier = float(((torch.sigmoid(model(vx)) - vy) ** 2).mean())
        curve.append(dict(epoch=epoch, train_loss=total / len(tx), validation_brier=brier))
        if brier < best[0]:
            best = (brier, epoch, copy.deepcopy(model.state_dict()))
        elif epoch - best[1] >= patience:
            break
    model.load_state_dict(best[2])
    model.eval()
    return dict(curve=curve, best_epoch=best[1])


def track_ball(detections, rim):
    """Сопроводить мяч фильтром Калмана, используя только доступное прошлое.

    Аргументы:
        detections (list): шаги (frame, time_s, объекты). Каждый объект -
            словарь с class_name, confidence и box = [x1, y1, x2, y2].
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[dict]: по одному состоянию на шаг: frame, time_s, observed,
            x, y, vx, vy. Координаты - в пикселях, скорости - в пикселях/с.
            До появления состояния x, y, vx, vy равны None.

    Обработайте пропуски и выбросы. При прогнозе без принятого наблюдения
    observed = False. Входные данные не изменяйте.
    """
    rim = np.asarray(rim, dtype=float)
    w = float(rim[2] - rim[0])
    H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    R = np.eye(2) * (BALL_MEAS_STD * w) ** 2
    x = P = None
    last_obs_t = None
    prev_t = None
    rejected = 0
    rows = []
    for frame, t, objects in detections:
        t = float(t)
        found = [o for o in objects if o["class_name"] == "ball" and o["confidence"] >= BALL_MIN_CONF]
        balls = [np.array([(o["box"][0] + o["box"][2]) / 2, (o["box"][1] + o["box"][3]) / 2]) for o in found]
        confs = [o["confidence"] for o in found]
        strong = int(np.argmax(confs)) if found and max(confs) >= BALL_INIT_CONF else None
        if x is not None and t - last_obs_t > BALL_MAX_GAP_S:
            x = P = None
        if x is not None:
            dt = t - prev_t
            F = np.eye(4)
            F[0, 2] = F[1, 3] = dt
            G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
            Q = G @ G.T * (BALL_ACCEL * w) ** 2
            x = F @ x
            P = F @ P @ F.T + Q
        observed = False
        if x is None:
            if strong is not None:
                z = balls[strong]
                x = np.array([z[0], z[1], 0.0, 0.0])
                P = np.diag([R[0, 0], R[1, 1], (10 * w) ** 2, (10 * w) ** 2])
                last_obs_t = t
                observed = True
                rejected = 0
        elif balls:
            S = H @ P @ H.T + R
            Si = np.linalg.inv(S)
            d2 = [float((z - H @ x) @ Si @ (z - H @ x)) for z in balls]
            best = int(np.argmin(d2))
            if d2[best] <= BALL_GATE:
                y = balls[best] - H @ x
                K = P @ H.T @ Si
                x = x + K @ y
                I_KH = np.eye(4) - K @ H
                P = I_KH @ P @ I_KH.T + K @ R @ K.T
                last_obs_t = t
                observed = True
                rejected = 0
            else:
                rejected += strong is not None
                if strong is not None and rejected >= BALL_REINIT_STEPS:
                    z = balls[strong]
                    x = np.array([z[0], z[1], 0.0, 0.0])
                    P = np.diag([R[0, 0], R[1, 1], (10 * w) ** 2, (10 * w) ** 2])
                    last_obs_t = t
                    observed = True
                    rejected = 0
        prev_t = t
        row = dict(frame=frame, time_s=t, observed=observed, x=None, y=None, vx=None, vy=None,
                   pred_x=None, pred_y=None)
        if x is not None:
            row.update(x=float(x[0]), y=float(x[1]), vx=float(x[2]), vy=float(x[3]),
                       pred_x=float(x[0] + x[2] * FORECAST_S), pred_y=float(x[1] + x[3] * FORECAST_S))
        rows.append(row)
    return rows


def find_candidates(tracks, rim):
    """Найти попытки броска по движению мяча около кольца.

    Аргументы:
        tracks (list[dict]): состояния из track_ball.
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[float]: возрастающие времена кандидатов в секундах.
            Используйте время наблюдаемого кадра, без интерполяции назад.

    Подавляйте повторы. Правило пересечения и численные параметры
    для базового сравнения: линия rim_y1 - 0.5 * rim_width, ±1.5 * rim_width
    от центра по x, повторы ближе 1.2 с отбрасываются.
    """
    rim = np.asarray(rim, dtype=float)
    w = rim[2] - rim[0]
    cx = (rim[0] + rim[2]) / 2
    line = rim[1] - 0.5 * w
    result = []
    prev_y = None
    for r in tracks:
        if r["x"] is None:
            prev_y = None
            continue
        if not r["observed"]:
            continue
        if prev_y is not None and prev_y < line <= r["y"] and abs(r["x"] - cx) <= 1.5 * w:
            if not result or r["time_s"] - result[-1] >= 1.2:
                result.append(float(r["time_s"]))
        prev_y = r["y"]
    return result
