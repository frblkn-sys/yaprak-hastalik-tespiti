# Yaprak Hastalığı Tespiti

Dijital Görüntü Çözümleme dersi projesi. Domates yaprağı fotoğraflarından
hastalığı klasik görüntü işleme yöntemleri ve makine öğrenmesiyle tespit eder;
hastalıktan etkilenen alanın yüzdesini hesaplar.

## Yöntem

1. **Ön işleme:** yeniden boyutlandırma, median filtre ile gürültü azaltma, isteğe bağlı CLAHE
2. **Bölütleme:** Lab renk uzayında arka plan rengine uzaklık üzerinden Otsu eşikleme ve morfolojik işlemlerle yaprak maskesi; HSV ton analiziyle hastalıklı bölge maskesi
3. **Öznitelik çıkarma:** yaprak maskesi içinden 37 öznitelik: renk (HSV/Lab istatistikleri, ton histogramı), leke (etkilenen alan, leke sayısı ve boyutu), doku (GLCM) ve şekil
4. **Sınıflandırma:** SVM (RBF, parametreler 5 katlı çapraz doğrulamayla seçilir) ve Random Forest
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
python train_day2.py           # Öznitelik çıkarma + SVM / Random Forest eğitimi
```

## Sonuçlar

10 domates sınıfı, sınıf başına 300 görüntü, %80 eğitim / %20 test (600 test görüntüsü):

| Model | Test doğruluğu |
|---|---|
| SVM (C=100, gamma=0.01) | %83,5 |
| Random Forest (300 ağaç) | %83,0 |

Random Forest'a göre öznitelik gruplarının katkısı: renk %58, doku %26, şekil %10, leke %7.

## Proje yapısı

```
config.py              Ayarlar (yollar, görüntü boyutu, HSV eşikleri)
demo_day1.py           Ön işleme ve bölütleme demosu
train_day2.py          Öznitelik çıkarma ve model eğitimi
src/
    data_loader.py     Veri setini okuma
    preprocessing.py   Ön işleme
    segmentation.py    Yaprak ve hastalık bölütleme
    features.py        Renk, leke, doku (GLCM) ve şekil öznitelikleri
    classifier.py      SVM ve Random Forest modelleri
```
