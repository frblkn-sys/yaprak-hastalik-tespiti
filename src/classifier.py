"""
Sınıflandırma modülü.

İki klasik makine öğrenmesi yöntemi kullanıyoruz:

  SVM (Destek Vektör Makinesi):
    Sınıfları birbirinden en geniş "boşlukla" (margin) ayıran sınırı arar.
    RBF çekirdeği sayesinde sınır düz bir çizgi olmak zorunda değildir,
    eğri sınırlar da çizebilir. Özniteliklerin ölçeğine duyarlıdır: biri
    0-1 arasında, diğeri 0-255 arasında olursa büyük olan baskın çıkar.
    Bu yüzden önce StandardScaler ile her özniteliği ortalaması 0,
    standart sapması 1 olacak şekilde ölçekliyoruz.

  Random Forest (Rastgele Orman):
    Çok sayıda karar ağacı eğitir; her ağaç verinin ve özniteliklerin
    rastgele bir alt kümesini görür. Tahmin, ağaçların oy çokluğudur.
    Tek bir ağaç ezberlemeye (overfitting) yatkındır, çok sayıda farklı
    ağacın ortalaması bunu azaltır. Ölçeklemeye ihtiyaç duymaz ve hangi
    özniteliğin ne kadar işe yaradığını (önem derecesi) verebilir.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config


def build_svm() -> GridSearchCV:
    """
    Ölçekleme + SVM, hiperparametreleri çapraz doğrulamayla seçilir.

    C     : Hatalara ne kadar ceza verilsin? Büyük C eğitim verisine daha
            sıkı uyar (ezberleme riski), küçük C daha yumuşak sınır çizer.
    gamma : RBF çekirdeğinin etki alanı. Büyük gamma -> her örnek sadece
            çok yakın komşularını etkiler (daha kıvrımlı sınır).
    En iyi (C, gamma) ikilisi eğitim verisi üzerinde 5 katlı çapraz
    doğrulamayla bulunur; test verisine hiç bakılmaz.
    """
    pipe = Pipeline([("olcek", StandardScaler()), ("svm", SVC(kernel="rbf"))])
    grid = {"svm__C": [1, 10, 100, 1000], "svm__gamma": ["scale", 0.003, 0.01, 0.1]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
    return GridSearchCV(pipe, grid, cv=cv, n_jobs=-1)


def build_random_forest() -> RandomForestClassifier:
    """300 ağaçlı Random Forest. n_jobs=-1: tüm işlemci çekirdeklerini kullan."""
    return RandomForestClassifier(n_estimators=300, random_state=config.RANDOM_SEED, n_jobs=-1)
