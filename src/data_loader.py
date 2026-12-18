"""
Veri yükleme modülü.

Beklenen klasör yapısı:

    data/raw/
        Tomato_healthy/
            resim1.jpg
            ...
        Tomato_Early_blight/
            ...

Her alt klasörün adı, o klasördeki görüntülerin sınıf etiketidir.
"""
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import config


def list_classes(data_dir: Path = config.DATA_DIR) -> list[str]:
    """Veri klasöründeki sınıf adlarını (alt klasör adlarını) alfabetik sırayla döndürür."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Veri klasörü bulunamadı: {data_dir}\n"
            "PlantVillage sınıf klasörlerini data/raw/ içine kopyalayın."
        )
    return sorted(p.name for p in data_dir.iterdir() if p.is_dir())


def list_image_paths(
    data_dir: Path = config.DATA_DIR,
    max_per_class: int | None = config.MAX_IMAGES_PER_CLASS,
    seed: int = config.RANDOM_SEED,
) -> list[tuple[Path, str]]:
    """
    Her sınıftan en fazla `max_per_class` görüntü seçip (yol, etiket) çiftleri döndürür.

    Seçim rastgele ama `seed` sabit olduğu için her çalıştırmada aynı görüntüler gelir.
    Bu, deneylerin tekrarlanabilir olmasını sağlar.
    """
    rng = random.Random(seed)
    items: list[tuple[Path, str]] = []

    for class_name in list_classes(data_dir):
        class_dir = Path(data_dir) / class_name
        paths = sorted(
            p for p in class_dir.iterdir()
            if p.suffix.lower() in config.IMAGE_EXTENSIONS
        )
        if max_per_class is not None and len(paths) > max_per_class:
            paths = rng.sample(paths, max_per_class)
        items.extend((p, class_name) for p in paths)

    return items


def load_image(path: Path) -> np.ndarray:
    """
    Görüntüyü BGR formatında okur.

    Not: cv2.imread, Windows'ta Türkçe karakter içeren yollarda (ör. "Masaüstü")
    başarısız olabiliyor. Bu yüzden dosyayı önce bayt olarak okuyup
    cv2.imdecode ile çözüyoruz.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return image


def dataset_summary(items: list[tuple[Path, str]]) -> dict[str, int]:
    """Her sınıfta kaç görüntü olduğunu döndürür."""
    return dict(sorted(Counter(label for _, label in items).items()))
