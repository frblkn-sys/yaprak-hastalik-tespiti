"""
Bölütleme (segmentation) modülü.

İki aşamalı bölütleme yapıyoruz:
  1. Yaprak / arka plan ayrımı  -> yaprak maskesi
  2. Yaprak içinde sağlıklı / hastalıklı doku ayrımı -> hastalık maskesi

Neden HSV renk uzayı?
  RGB'de bir pikselin rengi ile parlaklığı üç kanala karışık dağılmıştır;
  gölgedeki bir yeşil ile güneşteki bir yeşilin RGB değerleri çok farklıdır.
  HSV'de ise renk tonu (Hue), doygunluk (Saturation) ve parlaklık (Value)
  ayrı kanallardadır. Böylece "yeşil mi, kahverengi mi?" sorusunu ışıktan
  büyük ölçüde bağımsız olarak sadece H kanalına bakarak cevaplayabiliriz.
  Hastalık maskesi bu yüzden HSV ile bulunur.

Yaprak maskesi için ise Lab renk uzayı kullanılır: arka planı ve gölgeleri
yapraktan ayırmakta HSV'nin doygunluk kanalından daha başarılıdır
(bkz. _leaf_channel).
"""
import cv2
import numpy as np

import config


def _kernel(size: int = config.MORPH_KERNEL_SIZE) -> np.ndarray:
    """Morfolojik işlemler için eliptik yapı elemanı (yuvarlak şekiller için daha doğal)."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Maskedeki en büyük bağlı bölgeyi bırakır (yaprak), geri kalan küçük parçaları siler."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:  # Sadece arka plan var
        return mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])  # 0 numaralı etiket arka plan
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """
    Maskenin içindeki delikleri doldurur.

    Yaprağın üzerindeki kahverengi lekeler bazen arka plan gibi algılanıp
    maskede delik oluşturur. Köşeden başlayarak arka planı "taşırma ile
    doldurur" (flood fill), sonra bunun tersini alırsak sadece kapalı
    delikler kalır; bunları maskeye ekleriz.
    """
    h, w = mask.shape
    flood = mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask, holes)


def _leaf_channel(image: np.ndarray, border: int = 8) -> np.ndarray:
    """
    Her pikselin arka plan renginden ne kadar farklı olduğunu gösteren tek kanallı görüntü üretir.
    Yaprak parlak, arka plan ve gölge koyu görünür.

    Lab renk uzayında L* parlaklığı, a* (yeşil-kırmızı) ve b* (mavi-sarı) ise
    rengi taşır. Gölge, arka planın sadece daha karanlık halidir: L* düşer ama
    a*, b* pek değişmez. Bu yüzden uzaklığı yalnızca (a*, b*) düzleminde
    ölçüyoruz; gölgeler arka planla birlikte elenir.

    Arka plan rengi her görüntü için ayrı tahmin edilir: görüntünün kenarındaki
    `border` piksel genişliğindeki şeridin medyanı. PlantVillage'da yaprak
    genellikle ortadadır, kenarlar çoğunlukla arka plandır; medyan, kenara
    değen yaprak parçalarından az etkilenir. Sabit bir renk yönü kullanmak
    (ör. "sarı/yeşil olan yapraktır") bej arka planlı fotoğraflarda kahverengi
    lekeleri arka plan sanıyordu.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    edge = np.concatenate([
        lab[:border].reshape(-1, 3), lab[-border:].reshape(-1, 3),
        lab[:, :border].reshape(-1, 3), lab[:, -border:].reshape(-1, 3),
    ])
    _, bg_a, bg_b = np.median(edge, axis=0)
    distance = np.hypot(lab[:, :, 1] - bg_a, lab[:, :, 2] - bg_b)
    # Uzaklıklar çoğunlukla 0-60 arasında; Otsu için 0-255 aralığına yayıyoruz
    return np.clip(distance * 4, 0, 255).astype(np.uint8)


def segment_leaf(image: np.ndarray) -> np.ndarray:
    """
    Yaprağı arka plandan ayırır. 0/255 değerli ikili maske döndürür.

    Adımlar:
      1. Lab uzayında her pikselin arka plan rengine uzaklığını hesapla
         (bkz. _leaf_channel): yaprak parlak, arka plan ve gölge koyu görünür.
      2. Otsu eşikleme: Histogramı iki gruba en iyi ayıran eşik değerini
         otomatik bulur; elle eşik seçmemize gerek kalmaz.
      3. Morfolojik kapama (closing): Yaprak içindeki küçük boşlukları kapatır.
         Morfolojik açma (opening): Arka plandaki küçük gürültü noktalarını siler.
      4. En büyük bağlı bölgeyi seç ve içindeki delikleri doldur.
    """
    channel = cv2.GaussianBlur(_leaf_channel(image), (5, 5), 0)

    _, mask = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(), iterations=1)

    mask = _largest_component(mask)
    mask = _fill_holes(mask)
    return mask


def _remove_small_spots(mask: np.ndarray, min_area: int = config.MIN_SPOT_AREA) -> np.ndarray:
    """Alanı min_area pikselden küçük lekeleri siler (gürültü kabul edilir)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def segment_disease(image: np.ndarray, leaf_mask: np.ndarray) -> np.ndarray:
    """
    Yaprak içindeki hastalıklı bölgeleri bulur. 0/255 ikili maske döndürür.

    Mantık: Önce "sağlıklı" pikseli tanımlıyoruz, sonra yaprak içinde
    sağlıklı olmayan her pikseli hastalıklı sayıyoruz.
      Sağlıklı = ton yeşil aralıkta  VE  yeterince doygun  VE  çok karanlık değil

    Yaprak maskesini 1 kez aşındırıyoruz (erode): Yaprak kenarındaki pikseller
    arka planla karıştığı için rengi bozuk çıkar ve yanlışlıkla leke sanılabilir.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    lo, hi = config.HEALTHY_HUE_RANGE
    healthy = (
        (h >= lo) & (h <= hi)
        & (s >= config.HEALTHY_MIN_SATURATION)
        & (v > config.DARK_SPOT_MAX_VALUE)
    )

    inner_leaf = cv2.erode(leaf_mask, _kernel(3), iterations=1) > 0
    disease = np.where(inner_leaf & ~healthy, 255, 0).astype(np.uint8)

    # Açma ile tek tük yanlış pikselleri temizle, sonra çok küçük lekeleri at
    disease = cv2.morphologyEx(disease, cv2.MORPH_OPEN, _kernel(3), iterations=1)
    disease = _remove_small_spots(disease)
    return disease


def affected_ratio(leaf_mask: np.ndarray, disease_mask: np.ndarray) -> float:
    """Hastalıklı alanın yaprak alanına oranı (yüzde)."""
    leaf_area = int(np.count_nonzero(leaf_mask))
    if leaf_area == 0:
        return 0.0
    return 100.0 * np.count_nonzero(disease_mask) / leaf_area


def make_overlay(image: np.ndarray, leaf_mask: np.ndarray, disease_mask: np.ndarray) -> np.ndarray:
    """Hastalıklı bölgeleri kırmızıyla boyar, yaprak sınırını yeşil çizgiyle çizer."""
    overlay = image.copy()
    red = np.zeros_like(image)
    red[:] = (0, 0, 255)  # BGR
    spots = disease_mask > 0
    overlay[spots] = cv2.addWeighted(image, 0.4, red, 0.6, 0)[spots]

    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    return overlay


def analyze(image: np.ndarray) -> dict:
    """Bir (ön işlenmiş) görüntü için tüm bölütleme adımlarını çalıştırır."""
    leaf_mask = segment_leaf(image)
    disease_mask = segment_disease(image, leaf_mask)
    n_spots = max(cv2.connectedComponents(disease_mask)[0] - 1, 0)
    return {
        "leaf_mask": leaf_mask,
        "disease_mask": disease_mask,
        "affected_percent": affected_ratio(leaf_mask, disease_mask),
        "spot_count": n_spots,
        "overlay": make_overlay(image, leaf_mask, disease_mask),
    }
