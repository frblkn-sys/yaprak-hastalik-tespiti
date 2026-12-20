"""
Proje genelinde kullanılan ayarlar.

Tüm sabit değerler (klasör yolları, görüntü boyutu, HSV eşikleri) burada
toplanır. Böylece bir değeri değiştirmek istediğimizde kodun içinde aramak
yerine sadece bu dosyayı düzenleriz.
"""
from pathlib import Path

# --- Klasörler ---------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "raw"      # Her sınıf için bir alt klasör
OUTPUT_DIR = ROOT_DIR / "outputs"         # Üretilen görseller ve sonuçlar

# --- Veri --------------------------------------------------------------------
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MAX_IMAGES_PER_CLASS = 300   # Eğitim süresini makul tutmak için sınıf başına sınır
RANDOM_SEED = 42             # Sonuçların her çalıştırmada aynı çıkması için
TEST_SIZE = 0.2              # Verinin test için ayrılan oranı

# Sınıf klasör adlarının Türkçe karşılıkları (rapor ve arayüzde gösterilir)
CLASS_NAMES_TR = {
    "Tomato_healthy": "Sağlıklı",
    "Tomato_Bacterial_spot": "Bakteriyel leke",
    "Tomato_Early_blight": "Erken yanıklık",
    "Tomato_Late_blight": "Geç yanıklık",
    "Tomato_Leaf_Mold": "Yaprak küfü",
    "Tomato_Septoria_leaf_spot": "Septorya yaprak lekesi",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Kırmızı örümcek akarı",
    "Tomato__Target_Spot": "Hedef leke",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Sarı yaprak kıvırcıklık virüsü",
    "Tomato__Tomato_mosaic_virus": "Mozaik virüsü",
}


def class_name_tr(label: str) -> str:
    """Sınıf etiketinin Türkçesi; bilinmiyorsa etiketin kendisi."""
    return CLASS_NAMES_TR.get(label, label)

# --- Ön işleme ---------------------------------------------------------------
IMAGE_SIZE = (256, 256)      # (genişlik, yükseklik) - tüm görüntüler bu boyuta getirilir
DENOISE_KERNEL = 5           # Median / Gaussian filtre çekirdek boyutu (tek sayı olmalı)

# --- Bölütleme (HSV) ---------------------------------------------------------
# OpenCV'de HSV aralıkları: H 0-179, S 0-255, V 0-255
# Sağlıklı yaprak dokusu yeşil tonlardadır. Bu aralığın dışında kalan
# (sarı, kahverengi, siyah) yaprak pikselleri "hastalıklı" kabul edilir.
# Değerler PlantVillage domates görüntülerinde denenerek seçildi: daha sıkı
# eşikler (ör. S >= 40, V > 60) sağlıklı yaprağın soluk yeşil damarlarını ve
# gölgede kalan koyu yeşil kısımlarını yanlışlıkla leke sayıyordu.
HEALTHY_HUE_RANGE = (33, 90)     # Yeşil ton aralığı
HEALTHY_MIN_SATURATION = 20      # Bundan soluk pikseller sağlıklı yeşil sayılmaz
DARK_SPOT_MAX_VALUE = 35         # Bundan karanlık pikseller (siyah lekeler) hastalıklı

MORPH_KERNEL_SIZE = 5            # Morfolojik işlemlerde kullanılan çekirdek boyutu
MIN_SPOT_AREA = 15               # Bundan küçük lekeler gürültü kabul edilip silinir
