# Yaprak Hastalığı Tespiti

Dijital Görüntü Çözümleme dersi projesi. Domates yaprağı fotoğraflarından
hastalığı klasik görüntü işleme yöntemleri ve makine öğrenmesiyle tespit eder;
hastalıktan etkilenen alanın yüzdesini hesaplar.

## Yöntem

1. **Ön işleme:** yeniden boyutlandırma, median filtre ile gürültü azaltma, isteğe bağlı CLAHE
2. **Bölütleme:** Lab renk uzayında arka plan rengine uzaklık üzerinden Otsu eşikleme ve morfolojik işlemlerle yaprak maskesi; HSV ton analiziyle hastalıklı bölge maskesi
3. **Öznitelik çıkarma:** yaprak maskesi içinden 37 öznitelik: renk (HSV/Lab istatistikleri, ton histogramı), leke (etkilenen alan, leke sayısı ve boyutu), doku (GLCM) ve şekil
4. **Sınıflandırma:** SVM (RBF, parametreler 5 katlı çapraz doğrulamayla seçilir) ve Random Forest
5. **Değerlendirme:** karışıklık matrisi, sınıf bazında kesinlik/duyarlılık/F1, öznitelik gruplarının katkısı
6. **Arayüz:** fotoğraf seçip hastalık tahminini ve işaretlenmiş görüntüyü gösteren Tkinter penceresi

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
python evaluate_day3.py        # Karışıklık matrisleri ve rapor (outputs/day3_*)
python app.py                  # Arayüz: fotoğraf seç, tahmini gör
```

`evaluate_day3.py` ve `app.py` için önce `train_day2.py` çalıştırılmış olmalı.

## Sonuçlar

10 domates sınıfı, sınıf başına 300 görüntü, %80 eğitim / %20 test (600 test görüntüsü):

| Model | Test doğruluğu | Makro F1 |
|---|---|---|
| SVM (C=100, gamma=0.01) | %83,5 | 0,834 |
| Random Forest (300 ağaç) | %83,0 | 0,829 |

- **En kolay sınıflar** (SVM, F1): sağlıklı 0,96, mozaik virüsü 0,93, sarı yaprak kıvırcıklık virüsü 0,92.
- **En zor sınıflar:** erken yanıklık 0,68 ve geç yanıklık 0,73. Bu iki sınıf en çok birbiriyle
  karışıyor (ikisi de kahverengi, iç içe halkalı lekeler yapıyor).

**Öznitelik gruplarının katkısı (SVM, test doğruluğu):**

| Grup | Grup çıkarılınca | Sadece bu grup |
|---|---|---|
| Renk | %69,2 | %75,0 |
| Leke | %81,8 | %23,7 |
| Doku | %80,5 | %52,3 |
| Şekil | %84,7 | %28,5 |

Renk en önemli grup; doku ikinci. Şekil öznitelikleri çıkarıldığında doğruluk biraz artıyor
(%83,5 → %84,7), yani SVM için katkıları yok. Model test sonucuna bakılarak değiştirilmedi,
çünkü bu, test kümesini model seçiminde kullanmak (veri sızıntısı) olurdu.

## Proje yapısı

```
config.py              Ayarlar (yollar, görüntü boyutu, HSV eşikleri)
demo_day1.py           Ön işleme ve bölütleme demosu
train_day2.py          Öznitelik çıkarma ve model eğitimi
evaluate_day3.py       Modellerin değerlendirilmesi
app.py                 Grafik arayüz
src/
    data_loader.py     Veri setini okuma
    preprocessing.py   Ön işleme
    segmentation.py    Yaprak ve hastalık bölütleme
    features.py        Renk, leke, doku (GLCM) ve şekil öznitelikleri
    classifier.py      SVM ve Random Forest modelleri
```
