"""
2. gün: öznitelik çıkarma + sınıflandırıcı eğitimi.

Kullanım:
    python train_day2.py            # Öznitelikleri çıkar (ya da önbellekten oku), modelleri eğit
    python train_day2.py --yeniden  # Öznitelikleri önbelleği yok sayarak yeniden çıkar

Adımlar:
  1. Her sınıftan en fazla 300 görüntü (config.MAX_IMAGES_PER_CLASS) okunur,
     ön işlenir ve öznitelikleri çıkarılır. Sonuç outputs/features.npz
     dosyasına kaydedilir; bir sonraki çalıştırmada tekrar hesaplanmaz.
  2. Veri %80 eğitim / %20 test olarak ayrılır. Ayırma "katmanlı"dır
     (stratified): her sınıfın oranı iki kümede de aynı kalır.
  3. SVM ve Random Forest eğitim kümesiyle eğitilir, test kümesiyle ölçülür.
  4. Modeller outputs/models/ klasörüne kaydedilir (3. gün kullanılacak).
"""
import argparse
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

import config
from src.classifier import build_random_forest, build_svm
from src.data_loader import dataset_summary, list_image_paths, load_image
from src.features import extract_features, feature_group
from src.preprocessing import preprocess

FEATURES_PATH = config.OUTPUT_DIR / "features.npz"
MODELS_DIR = config.OUTPUT_DIR / "models"


def build_dataset(force: bool = False) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Öznitelik matrisini (X), etiketleri (y), öznitelik adlarını ve dosya yollarını döndürür."""
    if FEATURES_PATH.exists() and not force:
        data = np.load(FEATURES_PATH, allow_pickle=False)
        print(f"Öznitelikler önbellekten okundu: {FEATURES_PATH.name}")
        return data["X"], data["y"], list(data["names"]), data["paths"]

    items = list_image_paths()
    print("Veri seti (sınıf: kullanılan görüntü sayısı):")
    for name, count in dataset_summary(items).items():
        print(f"  {name}: {count}")

    rows, labels, paths, names = [], [], [], None
    start = time.time()
    for i, (path, label) in enumerate(items, 1):
        feats = extract_features(preprocess(load_image(path)))
        names = names or list(feats)
        rows.append([feats[n] for n in names])
        labels.append(label)
        paths.append(str(path))
        if i % 500 == 0 or i == len(items):
            print(f"  {i}/{len(items)} görüntü işlendi ({time.time() - start:.0f} sn)")

    X, y = np.array(rows, dtype=np.float32), np.array(labels)
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FEATURES_PATH, X=X, y=y, names=np.array(names), paths=np.array(paths))
    return X, y, names, np.array(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="2. gün: öznitelik çıkarma ve sınıflandırma")
    parser.add_argument("--yeniden", action="store_true", help="Öznitelikleri yeniden çıkar")
    args = parser.parse_args()

    X, y, names, paths = build_dataset(force=args.yeniden)
    groups = [feature_group(n) for n in names]
    print(f"\nÖznitelik matrisi: {X.shape[0]} görüntü × {X.shape[1]} öznitelik "
          f"({', '.join(f'{g}: {groups.count(g)}' for g in dict.fromkeys(groups))})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_SEED)
    print(f"Eğitim: {len(y_train)}  Test: {len(y_test)}\n")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models = {"svm": build_svm(), "random_forest": build_random_forest()}
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        extra = f"  en iyi parametreler: {model.best_params_}" if hasattr(model, "best_params_") else ""
        print(f"{name:<14} test doğruluğu: %{100 * acc:.1f}  ({time.time() - start:.0f} sn){extra}")
        best = model.best_estimator_ if hasattr(model, "best_estimator_") else model
        joblib.dump({"model": best, "feature_names": names}, MODELS_DIR / f"{name}.joblib")

    rf = models["random_forest"]
    importance = {}
    for g, imp in zip(groups, rf.feature_importances_):
        importance[g] = importance.get(g, 0.0) + imp
    print("\nRandom Forest'a göre öznitelik gruplarının önemi:")
    for g, imp in sorted(importance.items(), key=lambda kv: -kv[1]):
        print(f"  {g:<6} %{100 * imp:.1f}")

    print(f"\nModeller kaydedildi: {MODELS_DIR}")


if __name__ == "__main__":
    main()
