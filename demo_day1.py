"""
1. gün demosu: ön işleme + bölütleme adımlarını görselleştirir.

Kullanım:
    python demo_day1.py                 # Veri setindeki her sınıftan 1 rastgele görüntü
    python demo_day1.py --image yol.jpg # Belirli bir görüntü
    python demo_day1.py --sample        # Veri seti yokken yapay örnek yaprakla test
    python demo_day1.py --show          # Sonuçları ekranda da göster

Çıktılar outputs/ klasörüne kaydedilir.
"""
import argparse
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np

import config
from src.data_loader import dataset_summary, list_image_paths, load_image
from src.preprocessing import preprocess
from src.segmentation import analyze


def make_synthetic_leaf(size: int = 256, seed: int = 0) -> np.ndarray:
    """Gri arka plan üzerinde, kahverengi lekeli yeşil bir yaprak çizer (test amaçlı)."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (170, 175, 180), np.uint8)          # gri arka plan (BGR)
    center = (size // 2, size // 2)
    cv2.ellipse(img, center, (95, 60), 30, 0, 360, (40, 140, 60), -1)   # yeşil yaprak
    for _ in range(6):                                                  # kahverengi lekeler
        x = int(center[0] + rng.integers(-55, 55))
        y = int(center[1] + rng.integers(-30, 30))
        cv2.circle(img, (x, y), int(rng.integers(6, 14)), (30, 70, 120), -1)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def visualize(image: np.ndarray, result: dict, title: str, save_path: Path, show: bool) -> None:
    """Orijinal, maskeler ve işaretlenmiş görüntüyü tek bir şekilde yan yana çizer."""
    import matplotlib.pyplot as plt

    panels = [
        (cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "Ön işlenmiş görüntü", None),
        (result["leaf_mask"], "Yaprak maskesi", "gray"),
        (result["disease_mask"], "Hastalık maskesi", "gray"),
        (cv2.cvtColor(result["overlay"], cv2.COLOR_BGR2RGB),
         f"Etkilenen alan: %{result['affected_percent']:.1f}", None),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, (img, name, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=110)
    if show:
        plt.show()
    plt.close(fig)


def run_one(raw: np.ndarray, title: str, out_name: str, show: bool) -> None:
    image = preprocess(raw)
    result = analyze(image)
    save_path = config.OUTPUT_DIR / f"day1_{out_name}.png"
    visualize(image, result, title, save_path, show)
    print(f"  {title:<45} etkilenen alan: %{result['affected_percent']:5.1f}  "
          f"leke sayısı: {result['spot_count']:3d}  -> {save_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="1. gün: ön işleme ve bölütleme demosu")
    parser.add_argument("--image", type=Path, help="Tek bir görüntü yolu")
    parser.add_argument("--sample", action="store_true", help="Yapay test yaprağı kullan")
    parser.add_argument("--show", action="store_true", help="Sonuçları ekranda göster")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")  # Pencere açmadan sadece dosyaya kaydet

    print("Sonuçlar:")
    if args.sample:
        run_one(make_synthetic_leaf(), "Yapay örnek yaprak", "sample", args.show)
    elif args.image:
        run_one(load_image(args.image), args.image.name, args.image.stem, args.show)
    else:
        items = list_image_paths()
        summary = dataset_summary(items)
        print("Veri seti özeti (sınıf: görüntü sayısı):")
        for name, count in summary.items():
            print(f"  {name}: {count}")
        print()
        rng = random.Random(config.RANDOM_SEED)
        for class_name in summary:
            path = rng.choice([p for p, label in items if label == class_name])
            run_one(load_image(path), class_name, class_name, args.show)

    print(f"\nGörseller kaydedildi: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
