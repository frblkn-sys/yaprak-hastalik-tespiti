"""
Öznitelik (feature) çıkarma modülü.

Sınıflandırıcı (SVM, Random Forest) görüntünün kendisiyle değil, görüntüyü
özetleyen sayılarla çalışır. Her görüntüyü sabit uzunlukta bir sayı dizisine
(öznitelik vektörüne) çeviriyoruz. Dört grup öznitelik var:

  1. Renk   : Hastalıklar yaprağın rengini değiştirir (sararma, kahverengileşme).
  2. Leke   : Bölütlemeden gelen etkilenen alan ve leke sayısı/boyutu.
  3. Doku   : GLCM ile yüzeyin pürüzlülüğü (mozaik, küf gibi desenler).
  4. Şekil  : Yaprağın biçimi (kıvrılma, büzüşme).

Tüm öznitelikler sadece yaprak maskesinin içinden hesaplanır; arka plan
sonuçlara karışmaz.
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from src.segmentation import analyze

HUE_BINS = 8                                   # Ton histogramı kutu sayısı
GLCM_LEVELS = 32                               # GLCM için gri seviye sayısı
GLCM_DISTANCES = [1, 3]                        # Komşu piksel uzaklıkları
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]  # 0°, 45°, 90°, 135°
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]


def color_features(image: np.ndarray, leaf_mask: np.ndarray) -> dict[str, float]:
    """
    Yaprak içindeki piksellerin renk istatistikleri.

    - HSV ve Lab kanallarının ortalaması ve standart sapması (12 değer).
      Ortalama "genel renk", standart sapma "renk ne kadar karışık" demektir:
      lekeli bir yaprakta renkler daha çeşitli olduğu için sapma büyür.
    - Ton (H) histogramı (8 değer): Yaprağın ne kadarının hangi renk tonunda
      olduğu. Toplamı 1 olacak şekilde normalize edilir, böylece yaprağın
      büyüklüğünden etkilenmez.
    """
    inside = leaf_mask > 0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[inside].astype(np.float32)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[inside].astype(np.float32)

    feats = {}
    for space, pixels, names in (("hsv", hsv, "HSV"), ("lab", lab, "LAB")):
        for i, ch in enumerate(names):
            feats[f"{space}_{ch}_ort"] = float(pixels[:, i].mean())
            feats[f"{space}_{ch}_std"] = float(pixels[:, i].std())

    hist, _ = np.histogram(hsv[:, 0], bins=HUE_BINS, range=(0, 180))
    hist = hist / max(hist.sum(), 1)
    for i, v in enumerate(hist):
        feats[f"ton_hist_{i}"] = float(v)
    return feats


def spot_features(result: dict) -> dict[str, float]:
    """Bölütleme sonucundan leke öznitelikleri: alan yüzdesi, leke sayısı, ortalama leke boyutu."""
    spots = result["spot_count"]
    area = int(np.count_nonzero(result["disease_mask"]))
    return {
        "etkilenen_yuzde": float(result["affected_percent"]),
        "leke_sayisi": float(spots),
        "ort_leke_alani": area / spots if spots else 0.0,
    }


def texture_features(image: np.ndarray, leaf_mask: np.ndarray) -> dict[str, float]:
    """
    GLCM (Gray-Level Co-occurrence Matrix / Gri Seviye Eş-Oluşum Matrisi) doku öznitelikleri.

    GLCM, "parlaklığı i olan bir pikselin, belirli bir yön ve uzaklıktaki
    komşusunun parlaklığı ne sıklıkla j oluyor?" sorusunun cevaplarını tutan
    bir tablodur. Bu tablodan yüzeyi özetleyen sayılar hesaplanır:
      - contrast      : Komşu pikseller arasındaki fark büyük mü? (pürüzlü yüzey -> büyük)
      - dissimilarity : Contrast'a benzer, farkın karesi yerine mutlak değeri
      - homogeneity   : Komşular birbirine benziyor mu? (düz yüzey -> büyük)
      - energy        : Desen ne kadar düzenli/tekrarlı?
      - correlation   : Komşu parlaklıklar arasında doğrusal ilişki var mı?

    Arka planı dışarıda tutmak için: yaprak piksellerini 1..32 seviyeye,
    arka planı 0'a koyuyoruz; matrisin 0. satır ve sütununu (arka planla
    ilgili tüm çiftler) atıyoruz. 256 yerine 32 seviye kullanıyoruz; aksi
    halde tablo 256×256 olur ve çok seyrek (çoğu hücre boş) kalır.
    Her özellik 4 yönün ortalaması alınarak döndürülür (yönden bağımsız olsun).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    quantized = (gray.astype(np.uint16) * GLCM_LEVELS // 256 + 1).astype(np.uint8)
    quantized[leaf_mask == 0] = 0

    glcm = graycomatrix(quantized, GLCM_DISTANCES, GLCM_ANGLES,
                        levels=GLCM_LEVELS + 1, symmetric=True, normed=False)
    glcm = glcm[1:, 1:].astype(np.float64)    # Arka planlı çiftleri at
    # graycoprops her (uzaklık, açı) tablosunu kendisi normalize ediyor

    feats = {}
    for prop in GLCM_PROPS:
        values = graycoprops(glcm, prop)       # şekil: (uzaklık sayısı, açı sayısı)
        for d_idx, d in enumerate(GLCM_DISTANCES):
            feats[f"glcm_{prop}_d{d}"] = float(values[d_idx].mean())
    return feats


def shape_features(leaf_mask: np.ndarray) -> dict[str, float]:
    """
    Yaprak maskesinin şekil öznitelikleri (boyuttan bağımsız oranlar):
      - dairesellik : 4π·alan / çevre²  (daire = 1, girintili-çıkıntılı şekil -> 0'a yakın)
      - doluluk     : alan / dışbükey örtü alanı  (kıvrılmış, yenmiş yaprak -> düşük)
      - kaplama     : alan / çevreleyen dikdörtgen alanı
      - en_boy      : çevreleyen dikdörtgenin kısa kenarı / uzun kenarı
    """
    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"dairesellik": 0.0, "doluluk": 0.0, "kaplama": 0.0, "en_boy": 0.0}
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, closed=True)
    hull_area = cv2.contourArea(cv2.convexHull(c))
    (_, _), (w, h), _ = cv2.minAreaRect(c)     # Döndürülmüş en küçük dikdörtgen
    return {
        "dairesellik": 4 * np.pi * area / perimeter ** 2 if perimeter else 0.0,
        "doluluk": area / hull_area if hull_area else 0.0,
        "kaplama": area / (w * h) if w * h else 0.0,
        "en_boy": min(w, h) / max(w, h) if max(w, h) else 0.0,
    }


def extract_features(image: np.ndarray) -> dict[str, float]:
    """
    Ön işlenmiş bir görüntünün tüm özniteliklerini {ad: değer} sözlüğü olarak döndürür.
    Sözlükteki sıra her görüntüde aynıdır; bu sıra öznitelik vektörünün sırasıdır.
    """
    result = analyze(image)
    leaf = result["leaf_mask"]
    feats = {}
    feats.update(color_features(image, leaf))
    feats.update(spot_features(result))
    feats.update(texture_features(image, leaf))
    feats.update(shape_features(leaf))
    return feats


FEATURE_GROUPS = {
    "renk": ("hsv_", "lab_", "ton_hist_"),
    "leke": ("etkilenen_yuzde", "leke_sayisi", "ort_leke_alani"),
    "doku": ("glcm_",),
    "sekil": ("dairesellik", "doluluk", "kaplama", "en_boy"),
}


def feature_group(name: str) -> str:
    """Bir özniteliğin hangi gruba ait olduğunu döndürür (ör. 'glcm_contrast_d1' -> 'doku')."""
    for group, prefixes in FEATURE_GROUPS.items():
        if name.startswith(prefixes):
            return group
    raise KeyError(name)
