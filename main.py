import wfdb
import numpy as np
from scipy.signal import butter, filtfilt
import os

# ───── параметры ─────
FS = 360          # частота дискретизации MIT-BIH
BEFORE = 90       # отсчётов до R-пика
AFTER  = 90       # отсчётов после R-пика
SEG_LEN = BEFORE + AFTER  # 180 отсчётов = 0.5 с

# Маппинг меток MIT-BIH → 5 классов AAMI
AAMI = {
    'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,        # Normal
    'A': 1, 'a': 1, 'J': 1, 'S': 1,                  # Supraventricular
    'V': 2, 'E': 2,                                    # Ventricular
    'F': 3,                                            # Fusion
    '/': 4, 'f': 4, 'Q': 4,                           # Unknown
}

RECORDS = [
    '100','101','102','103','104','105','106','107',
    '108','109','111','112','113','114','115','116',
    '117','118','119','121','122','123','124','200',
    '201','202','203','205','207','208','209','210',
    '212','213','214','215','217','219','220','221',
    '222','223','228','230','231','232','233','234'
]

def bandpass_filter(signal, lowcut=0.5, highcut=40.0, fs=FS, order=4):
    """Полосовой фильтр 0.5–40 Гц для подавления дрейфа и ВЧ-шума."""
    nyq = fs / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, signal)

def load_dataset(data_dir='.'):
    """Загружает все записи, фильтрует, нарезает сегменты."""
    segments, labels = [], []
    skipped = 0

    for rec_id in RECORDS:
        path = os.path.join(data_dir, rec_id)
        try:
            record = wfdb.rdrecord(path)
            ann    = wfdb.rdann(path, 'atr')
        except Exception as e:
            print(f"  Пропускаю {rec_id}: {e}")
            continue

        # Берём только канал MLII (индекс 0)
        raw = record.p_signal[:, 0].astype(np.float32)
        sig = bandpass_filter(raw).astype(np.float32)

        r_peaks  = ann.sample
        sym_list = ann.symbol

        for peak, sym in zip(r_peaks, sym_list):
            if sym not in AAMI:
                skipped += 1
                continue
            start = peak - BEFORE
            end   = peak + AFTER
            if start < 0 or end > len(sig):
                continue

            seg = sig[start:end]
            # Нормализация по амплитуде
            rng = seg.max() - seg.min()
            if rng > 1e-6:
                seg = (seg - seg.min()) / rng

            segments.append(seg)
            labels.append(AAMI[sym])

    X = np.array(segments, dtype=np.float32)
    y = np.array(labels,   dtype=np.int64)
    print(f"\nГотово! Сегментов: {len(X)}, пропущено меток: {skipped}")
    print(f"Форма X: {X.shape}")

    # Статистика по классам
    names = ['N (норма)', 'S (суправентр.)', 'V (желудочк.)', 'F (сливные)', 'Q (прочие)']
    for i, name in enumerate(names):
        print(f"  Класс {i} {name}: {(y == i).sum()} примеров")

    return X, y

if __name__ == '__main__':
    X, y = load_dataset(data_dir='.')
    np.save('X.npy', X)
    np.save('y.npy', y)
    print("\nСохранено: X.npy, y.npy")

import numpy as np
from numpy.linalg import svd, lstsq

def matrix_pencil_features(segment, M=6, L=None):
    """
    Извлекает признаки методом матричных пучков из сегмента ЭКГ.
    
    segment : np.array длиной N
    M       : число экспоненциальных компонент (порядок модели)
    L       : размер окна траекторной матрицы (по умолчанию N//2)
    
    Возвращает вектор признаков длиной 2*M + M = 3*M:
      - M нормированных сингулярных значений
      - M модулей полюсов |z_k|
      - M аргументов полюсов arg(z_k) / pi
    """
    N = len(segment)
    if L is None:
        L = N // 2  # оптимальный выбор по теории

    # 1. Строим матрицу Ханкеля (траекторную матрицу)
    #    размер: (N - L) x (L + 1)
    rows = N - L
    cols = L + 1
    Y = np.array([segment[i:i+cols] for i in range(rows)], dtype=np.float64)

    # 2. SVD и усечение до ранга M (денойзинг)
    U, s, Vh = svd(Y, full_matrices=False)
    # Нормированные сингулярные значения как признаки
    s_norm = s[:M] / (s[0] + 1e-10)

    Um = U[:, :M]
    Sm = np.diag(s[:M])
    Vm = Vh[:M, :]

    # 3. Формируем пару матриц Y1, Y2 (сдвиг по столбцам)
    Y1 = Vm[:, :-1]   # первые L столбцов
    Y2 = Vm[:, 1:]    # последние L столбцов

    # 4. Решаем обобщённую задачу на собственные значения
    #    Y2 = Z * Y1  =>  Z = Y2 * pinv(Y1)
    Z, _, _, _ = lstsq(Y1.T, Y2.T, rcond=None)
    Z = Z.T

    eigenvalues = np.linalg.eigvals(Z)

    # Берём M собственных значений с наибольшим модулем
    idx = np.argsort(np.abs(eigenvalues))[::-1][:M]
    poles = eigenvalues[idx]

    # Признаки из полюсов
    pole_abs = np.abs(poles)                        # затухание
    pole_arg = np.angle(poles) / np.pi              # нормированная частота

    # Собираем итоговый вектор признаков
    features = np.concatenate([s_norm, pole_abs, pole_arg])
    return features.astype(np.float32)


def extract_all_features(X, M=6):
    """Применяет matrix_pencil_features ко всем сегментам."""
    print(f"Извлекаю признаки для {len(X)} сегментов...")
    features = []
    for i, seg in enumerate(X):
        f = matrix_pencil_features(seg, M=M)
        features.append(f)
        if (i + 1) % 10000 == 0:
            print(f"  {i+1}/{len(X)}")
    F = np.array(features, dtype=np.float32)
    print(f"Готово! Форма матрицы признаков: {F.shape}")
    return F


if __name__ == '__main__':
    # Загружаем уже готовый датасет
    X = np.load('X.npy')
    y = np.load('y.npy')
    print(f"Загружено: X={X.shape}, y={y.shape}")

    # Извлекаем признаки матричных пучков
    F = extract_all_features(X, M=6)
    np.save('F.npy', F)
    print(f"\nСохранено: F.npy, размер признаков на сегмент: {F.shape[1]}")
    print(f"Пример признаков первого сегмента:\n  {F[0]}")

    import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import numpy as np

# ───── воспроизводимость ─────
torch.manual_seed(42)
np.random.seed(42)

# ───── 1. Загрузка данных ─────
X = np.load('X.npy')   # (109468, 180)
y = np.load('y.npy')   # (109468,)
F = np.load('F.npy')   # (109468, 18)

# Разбиение train/test = 80/20 (стратифицированное)
X_tr, X_te, F_tr, F_te, y_tr, y_te = train_test_split(
    X, F, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_tr)}, Test: {len(X_te)}")

# ───── 2. Балансировка классов (WeightedRandomSampler) ─────
class_counts = np.bincount(y_tr)
weights = 1.0 / class_counts[y_tr]
sampler = WeightedRandomSampler(weights, num_samples=len(y_tr), replacement=True)

def make_loader(Xs, Fs, ys, batch=128, sampler=None, shuffle=False):
    Xt = torch.tensor(Xs[:, None, :])          # (N, 1, 180) — канал для Conv1d
    Ft = torch.tensor(Fs)                       # (N, 18)
    yt = torch.tensor(ys, dtype=torch.long)
    ds = TensorDataset(Xt, Ft, yt)
    return DataLoader(ds, batch_size=batch, sampler=sampler, shuffle=shuffle)

train_loader = make_loader(X_tr, F_tr, y_tr, sampler=sampler)
test_loader  = make_loader(X_te, F_te, y_te, shuffle=False)

# ───── 3. Базовая 1D CNN ─────
class BaseCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, f=None):   # f игнорируется
        return self.fc(self.conv(x))

# ───── 4. Гибридная CNN + Matrix Pencil ─────
class HybridCNN(nn.Module):
    def __init__(self, feat_dim=18, num_classes=5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
        )
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, 32), nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 + 32, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, f):
        cnn_out = self.conv(x)                    # (B, 128, 8)
        cnn_flat = cnn_out.view(cnn_out.size(0), -1)  # (B, 1024)
        feat_out = self.feat_proj(f)              # (B, 32)
        combined = torch.cat([cnn_flat, feat_out], dim=1)  # (B, 1056)
        return self.fc(combined)

# ───── 5. Обучение ─────
def train_model(model, name, epochs=15):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*50}")
    print(f"Обучаю: {name}  |  устройство: {device}")
    print('='*50)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for xb, fb, yb in train_loader:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb, fb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:2d} | loss={total_loss/total:.4f} | train_acc={correct/total:.4f}")

    # ───── Оценка на тесте ─────
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, fb, yb in test_loader:
            xb, fb = xb.to(device), fb.to(device)
            preds = model(xb, fb).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(yb.numpy())

    names = ['N', 'S', 'V', 'F', 'Q']
    print(f"\nРезультаты {name} на тестовой выборке:")
    print(classification_report(all_true, all_preds, target_names=names, digits=3))
    macro_f1 = f1_score(all_true, all_preds, average='macro')
    print(f"Macro F1: {macro_f1:.4f}")
    return macro_f1

if __name__ == '__main__':
    f1_base   = train_model(BaseCNN(),   "Базовая CNN")
    f1_hybrid = train_model(HybridCNN(), "Гибридная CNN + Matrix Pencil")

    print("\n" + "="*50)
    print(f"ИТОГ:")
    print(f"  Базовая CNN:  Macro F1 = {f1_base:.4f}")
    print(f"  Гибридная:    Macro F1 = {f1_hybrid:.4f}")
    print(f"  Прирост:      {(f1_hybrid - f1_base)*100:+.2f} п.п.")