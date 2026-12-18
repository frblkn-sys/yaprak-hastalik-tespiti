"""
Ön işleme modülü.

Amaç: Farklı boyut ve kalitedeki görüntüleri sonraki adımlar için
standart hale getirmek.
  1. Yeniden boyutlandırma  -> tüm görüntüler aynı boyutta olsun
  2. Gürültü azaltma        -> küçük parazitler bölütlemeyi bozmasın
  3. (İsteğe bağlı) Kontrast iyileştirme -> karanlık/soluk fotoğraflar düzelsin
"""
import cv2
import numpy as np

import config


def resize_image(image: np.ndarray, size: tuple[int, int] = config.IMAGE_SIZE) -> np.ndarray:
    """
    Görüntüyü sabit boyuta getirir.

    INTER_AREA küçültmede en temiz sonucu veren enterpolasyon yöntemidir
    (piksel bloklarının ortalamasını alır, titreşim/aliasing oluşturmaz).
    """
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def denoise(image: np.ndarray, method: str = "median", ksize: int = config.DENOISE_KERNEL) -> np.ndarray:
    """
    Gürültü azaltma.

    - median  : Her pikseli komşularının ortancasıyla değiştirir. Tuz-biber
                gürültüsünü temizlerken kenarları korur. Leke sınırlarının
                bozulmaması için varsayılan olarak bunu kullanıyoruz.
    - gaussian: Komşuların ağırlıklı ortalamasını alır. Daha yumuşak sonuç
                verir ama kenarları biraz bulanıklaştırır.
    """
    if ksize % 2 == 0:
        raise ValueError("Çekirdek boyutu tek sayı olmalı (3, 5, 7 ...)")
    if method == "median":
        return cv2.medianBlur(image, ksize)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (ksize, ksize), 0)
    raise ValueError(f"Bilinmeyen yöntem: {method}")


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization) ile kontrast iyileştirme.

    Sadece HSV'nin V (parlaklık) kanalına uygulanır. Böylece renk tonu (H)
    değişmez; bu önemli, çünkü hastalık tespitini renk tonuna göre yapıyoruz.
    Normal histogram eşitlemenin aksine CLAHE görüntüyü küçük bölgelere ayırıp
    her birini ayrı eşitler ve gürültünün aşırı büyümesini clip_limit ile engeller.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    v = clahe.apply(v)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)


def preprocess(
    image: np.ndarray,
    size: tuple[int, int] = config.IMAGE_SIZE,
    denoise_method: str = "median",
    use_clahe: bool = False,
) -> np.ndarray:
    """Tüm ön işleme adımlarını sırayla uygular."""
    out = resize_image(image, size)
    out = denoise(out, method=denoise_method)
    if use_clahe:
        out = enhance_contrast(out)
    return out
