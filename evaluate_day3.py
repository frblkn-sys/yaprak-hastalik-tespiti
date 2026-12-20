"""
3. gün: modellerin değerlendirilmesi.

Kullanım:
    python evaluate_day3.py

Önce `python train_day2.py` çalıştırılmış olmalı (öznitelikler ve modeller).

Ürettikleri (outputs/ klasörüne):
  - day3_karisiklik_svm.png, day3_karisiklik_random_forest.png : karışıklık matrisleri
  - day3_oznitelik_gruplari.png : öznitelik gruplarının katkısı (çıkarma deneyi)
  - day3_rapor.txt : tüm sayısal sonuçlar

Ölçütler:
  - Doğruluk (accuracy): Doğru tahmin / tüm tahminler.
  - Kesinlik (precision): Model "X" dediğinde ne kadar haklı?
  - Duyarlılık (recall): Gerçekten X olanların ne kadarını yakaladı?
  - F1: Kesinlik ve duyarlılığın harmonik ortalaması (ikisi de yüksekse yüksek).
  - Karışıklık matrisi: Satır = gerçek sınıf, sütun = tahmin. Köşegen doğru
    tahminlerdir; köşegen dışı hücreler hangi sınıfın hangisiyle karıştığını gösterir.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import config
from src.classifier import load_features, load_model, split_dataset
from src.features import FEATURE_GROUPS, feature_group

OUT = config.OUTPUT_DIR
MODEL_TITLES = {"svm": "SVM", "random_forest": "Random Forest"}


def plot_confusion(cm: np.ndarray, labels: list[str], title: str, path) -> None:
    """Satır yüzdesine çevrilmiş karışıklık matrisini çizer (her satır toplamı %100)."""
    percent = 100 * cm / cm.sum(axis=1, keepdims=True)
    names = [config.class_name_tr(l) for l in labels]

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, f"%{percent[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if percent[i, j] > 50 else "black")
    fig.colorbar(im, ax=ax, label="Satır yüzdesi")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def most_confused(cm: np.ndarray, labels: list[str], top: int = 5) -> list[str]:
    """Köşegen dışındaki en büyük hücreler: en sık yapılan hatalar."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    lines = []
    for idx in np.argsort(off, axis=None)[::-1][:top]:
        i, j = np.unravel_index(idx, off.shape)
        if off[i, j] == 0:
            break
        lines.append(f"  {config.class_name_tr(labels[i])} -> {config.class_name_tr(labels[j])}: "
                     f"{off[i, j]} / {cm[i].sum()} test görüntüsü")
    return lines


def group_ablation(model, X_train, X_test, y_train, y_test, names) -> dict[str, tuple[float, float]]:
    """
    Öznitelik gruplarının katkısını ölçen deney. Her grup için modeli iki kez eğitir:
      - "çıkarılınca": o grup hariç tüm özniteliklerle -> doğruluk ne kadar düşüyor?
      - "tek başına" : sadece o grupla -> grup tek başına ne kadar iş görüyor?
    Modelin parametreleri (ör. SVM'in C, gamma) sabit tutulur, sadece öznitelikler değişir.
    """
    groups = np.array([feature_group(n) for n in names])
    results = {}
    for g in FEATURE_GROUPS:
        scores = []
        for keep in (groups != g, groups == g):
            m = clone(model).fit(X_train[:, keep], y_train)
            scores.append(accuracy_score(y_test, m.predict(X_test[:, keep])))
        results[g] = tuple(scores)
    return results


def plot_ablation(full_acc: float, results: dict, path) -> None:
    groups = list(results)
    without = [100 * results[g][0] for g in groups]
    alone = [100 * results[g][1] for g in groups]
    x = np.arange(len(groups))

    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.bar(x - 0.2, without, 0.4, label="Bu grup çıkarılınca", color="#4C78A8")
    ax.bar(x + 0.2, alone, 0.4, label="Sadece bu grup", color="#F58518")
    ax.axhline(100 * full_acc, color="gray", ls="--", label=f"Tüm öznitelikler (%{100 * full_acc:.1f})")
    for xi, (w, a) in enumerate(zip(without, alone)):
        ax.text(xi - 0.2, w + 1, f"%{w:.0f}", ha="center", fontsize=9)
        ax.text(xi + 0.2, a + 1, f"%{a:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x, [g.replace("sekil", "şekil") for g in groups])
    ax.set_ylabel("Test doğruluğu (%)")
    ax.set_ylim(0, 105)
    ax.set_title("SVM: öznitelik gruplarının katkısı")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    X, y, names, _ = load_features()
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    labels = sorted(set(y))
    report = [f"Test kümesi: {len(y_test)} görüntü ({len(labels)} sınıf, sınıf başına "
              f"{len(y_test) // len(labels)})", ""]

    svm_model = None
    for key, title in MODEL_TITLES.items():
        model, _ = load_model(key)
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")
        cm = confusion_matrix(y_test, pred, labels=labels)
        plot_confusion(cm, labels, f"{title} - karışıklık matrisi (doğruluk %{100 * acc:.1f})",
                       OUT / f"day3_karisiklik_{key}.png")

        report += [f"===== {title} =====",
                   f"Doğruluk: %{100 * acc:.1f}   Makro F1: {f1:.3f}", "",
                   classification_report(y_test, pred, labels=labels,
                                         target_names=[config.class_name_tr(l) for l in labels],
                                         digits=3),
                   "En sık karıştırılan sınıflar (gerçek -> tahmin):",
                   *most_confused(cm, labels), ""]
        print(f"{title:<14} doğruluk %{100 * acc:.1f}  makro F1 {f1:.3f}")
        if key == "svm":
            svm_model, svm_acc = model, acc

    print("\nÖznitelik grubu deneyi (SVM) çalışıyor...")
    ablation = group_ablation(svm_model, X_train, X_test, y_train, y_test, names)
    plot_ablation(svm_acc, ablation, OUT / "day3_oznitelik_gruplari.png")
    report += ["===== Öznitelik gruplarının katkısı (SVM) =====",
               f"Tüm öznitelikler: %{100 * svm_acc:.1f}",
               f"{'Grup':<8}{'Çıkarılınca':>14}{'Tek başına':>14}"]
    for g, (without, alone) in ablation.items():
        report.append(f"{g:<8}{100 * without:>13.1f}%{100 * alone:>13.1f}%")
        print(f"  {g:<6} çıkarılınca %{100 * without:.1f}   tek başına %{100 * alone:.1f}")

    (OUT / "day3_rapor.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nRapor ve grafikler kaydedildi: {OUT}")


if __name__ == "__main__":
    main()
