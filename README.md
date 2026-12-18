# Yaprak Hastalığı Tespiti

Dijital Görüntü Çözümleme dersi projesi. Domates yaprağı fotoğraflarından
hastalığı klasik görüntü işleme yöntemleri ve makine öğrenmesiyle tespit eder;
hastalıktan etkilenen alanın yüzdesini hesaplar.

## Yöntem

1. **Ön işleme:** yeniden boyutlandırma, median filtre ile gürültü azaltma, isteğe bağlı CLAHE
2. **Bölütleme:** HSV renk uzayında Otsu eşikleme ve morfolojik işlemlerle yaprak maskesi; ton analiziyle hastalıklı bölge maskesi
3. **Öznitelik çıkarma:** renk, doku (GLCM) ve şekil öznitelikleri *(geliştiriliyor)*
4. **Sınıflandırma:** SVM / Random Forest *(geliştiriliyor)*
5. **Değerlendirme ve arayüz** *(geliştiriliyor)*

## Kurulum

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Veri seti

[PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) veri setinden
domates sınıfları kullanılır. Sınıf klasörlerini `data/raw/` içine kopyalayın:

```
data/raw/
    Tomato_healthy/
    Tomato_Early_blight/
    Tomato_Late_blight/
    ...
```

Veri seti boyutu nedeniyle `data/` klasörü depoya dahil edilmemiştir.

## Çalıştırma

```bash
python demo_day1.py            # Her sınıftan bir örnek üzerinde bölütleme
python demo_day1.py --sample   # Veri seti olmadan yapay örnekle test
```

## Proje yapısı

```
config.py              Ayarlar (yollar, görüntü boyutu, HSV eşikleri)
demo_day1.py           Ön işleme ve bölütleme demosu
src/
    data_loader.py     Veri setini okuma
    preprocessing.py   Ön işleme
    segmentation.py    Yaprak ve hastalık bölütleme
```
