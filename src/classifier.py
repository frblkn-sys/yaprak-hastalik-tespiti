"""
Sınıflandırma modülü.

İki klasik makine öğrenmesi yöntemi kullanıyoruz:

  SVM (Destek Vektör Makinesi):
    Sınıfları birbirinden en geniş "boşlukla" (margin) ayıran sınırı arar.
    RBF çekirdeği sayesinde sınır düz bir çizgi olmak zorunda değildir,
    eğri sınırlar da çizebilir. Özniteliklerin ölçeğine duyarlıdır: biri
    0-1 arasında, diğeri 0-255 arasında olursa büyük olan baskın çıkar.
    Bu yüzden önce StandardScaler ile her özniteliği ortalaması 0,
    standart sapması 1 olacak şekilde ölçekliyoruz.

  Random Forest (Rastgele Orman):
    Çok sayıda karar ağacı eğitir; her ağaç verinin ve özniteliklerin
    rastgele bir alt kümesini görür. Tahmin, ağaçların oy çokluğudur.
    Tek bir ağaç ezberlemeye (overfitting) yatkındır, çok sayıda farklı
    ağacın ortalaması bunu azaltır. Ölçeklemeye ihtiyaç duymaz ve hangi
    özniteliğin ne kadar işe yaradığını (önem derecesi) verebilir.
"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config


FEATURES_PATH = config.OUTPUT_DIR / "features.npz"
MODELS_DIR = config.OUTPUT_DIR / "models"


def split_dataset(X: np.ndarray, y: np.ndarray):
    """
    Veriyi eğitim ve test kümelerine ayırır (X_train, X_test, y_train, y_test).

    Katmanlı (stratified) bölme: her sınıfın oranı iki kümede de aynı kalır.
    Sabit seed sayesinde eğitimde (2. gün) ve değerlendirmede (3. gün) birebir
    aynı test kümesi oluşur; değerlendirme hiç görülmemiş verilerle yapılır.
    """
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                            random_state=config.RANDOM_SEED)


def load_features():
    """train_day2.py'nin kaydettiği öznitelikleri okur: X, y, öznitelik adları, dosya yolları."""
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"{FEATURES_PATH} yok. Önce 'python train_day2.py' çalıştırın.")
    data = np.load(FEATURES_PATH, allow_pickle=False)
    return data["X"], data["y"], list(data["names"]), data["paths"]


def load_model(name: str) -> tuple:
    """Kaydedilmiş modeli ve eğitimde kullanılan öznitelik adlarını döndürür."""
    path = Path(MODELS_DIR) / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Önce 'python train_day2.py' çalıştırın.")
    saved = joblib.load(path)
    return saved["model"], saved["feature_names"]


def build_svm() -> GridSearchCV:
    """
    Ölçekleme + SVM, hiperparametreleri çapraz doğrulamayla seçilir.

    C     : Hatalara ne kadar ceza verilsin? Büyük C eğitim verisine daha
            sıkı uyar (ezberleme riski), küçük C daha yumuşak sınır çizer.
    gamma : RBF çekirdeğinin etki alanı. Büyük gamma -> her örnek sadece
            çok yakın komşularını etkiler (daha kıvrımlı sınır).
    En iyi (C, gamma) ikilisi eğitim verisi üzerinde 5 katlı çapraz
    doğrulamayla bulunur; test verisine hiç bakılmaz.
    """
    pipe = Pipeline([("olcek", StandardScaler()), ("svm", SVC(kernel="rbf"))])
    grid = {"svm__C": [1, 10, 100, 1000], "svm__gamma": ["scale", 0.003, 0.01, 0.1]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
    return GridSearchCV(pipe, grid, cv=cv, n_jobs=-1)


def build_random_forest() -> RandomForestClassifier:
    """300 ağaçlı Random Forest. n_jobs=-1: tüm işlemci çekirdeklerini kullan."""
    return RandomForestClassifier(n_estimators=300, random_state=config.RANDOM_SEED, n_jobs=-1)
