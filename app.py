"""
3. gün: grafik arayüz.

Kullanım:
    python app.py

"Görüntü seç" ile bir yaprak fotoğrafı seçilir. Program:
  1. Görüntüyü ön işler ve bölütler (1. gün),
  2. Özniteliklerini çıkarıp iki modelle hastalığı tahmin eder (2. gün),
  3. Orijinal ve hastalıklı bölgeleri işaretlenmiş görüntüyü yan yana gösterir.

Önce `python train_day2.py` çalıştırılmış olmalı (modeller outputs/models/ içinde).
Tkinter Python ile birlikte gelir; ek kurulum gerekmez.
"""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

import config
from src.classifier import load_model
from src.data_loader import load_image
from src.features import extract_features
from src.preprocessing import preprocess
from src.segmentation import analyze

DISPLAY_SIZE = 300  # Ekranda gösterilen görüntü boyutu (piksel)


def predict_image(path: Path, models: dict) -> dict:
    """
    Bir görüntü dosyası için tüm işlem hattını çalıştırır (arayüzden bağımsız).
    models: {"SVM": (model, öznitelik_adları), "Random Forest": (...)}
    """
    image = preprocess(load_image(path))
    seg = analyze(image)
    feats = extract_features(image)

    predictions = {}
    for title, (model, names) in models.items():
        x = np.array([[feats[n] for n in names]], dtype=np.float32)
        label = model.predict(x)[0]
        top = []
        if hasattr(model, "predict_proba"):  # Random Forest: ağaçların oy oranları
            proba = model.predict_proba(x)[0]
            order = np.argsort(proba)[::-1][:3]
            top = [(model.classes_[i], float(proba[i])) for i in order]
        predictions[title] = (label, top)

    return {"image": image, "overlay": seg["overlay"], "affected": seg["affected_percent"],
            "spots": seg["spot_count"], "predictions": predictions}


def to_photo(bgr: np.ndarray) -> ImageTk.PhotoImage:
    """OpenCV (BGR) görüntüsünü Tkinter'ın gösterebileceği biçime çevirir."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (DISPLAY_SIZE, DISPLAY_SIZE)), cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


class App(tk.Tk):
    def __init__(self, models: dict):
        super().__init__()
        self.models = models
        self.title("Yaprak Hastalığı Tespiti")
        self.resizable(False, False)
        self._photos = []  # Tkinter görüntüleri referans tutulmazsa ekrandan siliniyor

        top = tk.Frame(self, padx=10, pady=10)
        top.pack(fill="x")
        tk.Button(top, text="Görüntü seç…", command=self.choose, font=("Segoe UI", 11)).pack(side="left")
        self.file_label = tk.Label(top, text="Henüz görüntü seçilmedi", fg="gray")
        self.file_label.pack(side="left", padx=10)

        images = tk.Frame(self, padx=10)
        images.pack()
        self.panels = []
        for caption in ("Ön işlenmiş görüntü", "Hastalıklı bölgeler (kırmızı)"):
            frame = tk.Frame(images, padx=5)
            frame.pack(side="left")
            panel = tk.Label(frame, width=DISPLAY_SIZE, height=DISPLAY_SIZE, bg="#eeeeee")
            panel.pack()
            tk.Label(frame, text=caption).pack()
            self.panels.append(panel)

        self.result = tk.Label(self, text="", justify="left", anchor="w",
                               font=("Segoe UI", 11), padx=15, pady=10)
        self.result.pack(fill="x")

    def choose(self) -> None:
        start = config.DATA_DIR if config.DATA_DIR.exists() else Path.home()
        path = filedialog.askopenfilename(
            initialdir=start, title="Yaprak fotoğrafı seç",
            filetypes=[("Görüntüler", "*.jpg *.jpeg *.png *.bmp *.JPG"), ("Tüm dosyalar", "*.*")])
        if path:
            self.show(Path(path))

    def show(self, path: Path) -> None:
        try:
            r = predict_image(path, self.models)
        except Exception as exc:  # Bozuk dosya vb. -> program çökmesin, kullanıcıya söyle
            messagebox.showerror("Hata", f"Görüntü işlenemedi:\n{exc}")
            return

        self.file_label.config(text=path.name, fg="black")
        self._photos = [to_photo(r["image"]), to_photo(r["overlay"])]
        for panel, photo in zip(self.panels, self._photos):
            panel.config(image=photo, width=DISPLAY_SIZE, height=DISPLAY_SIZE)

        lines = []
        for title, (label, top) in r["predictions"].items():
            lines.append(f"{title} tahmini:  {config.class_name_tr(label)}")
            if top:
                lines.append("    " + "   ".join(f"{config.class_name_tr(l)} %{100 * p:.0f}"
                                                  for l, p in top))
        lines.append(f"Etkilenen alan:  %{r['affected']:.1f}     Leke sayısı:  {r['spots']}")
        self.result.config(text="\n".join(lines))


def load_models() -> dict:
    return {"SVM": load_model("svm"), "Random Forest": load_model("random_forest")}


def main() -> None:
    try:  # Windows'ta ekran ölçeklemesi (ör. %125) açıkken yazıların bulanık görünmesini önler
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass  # Windows değilse ya da eski Windows ise ayar gerekmez

    try:
        models = load_models()
    except FileNotFoundError as exc:
        print(exc)
        return
    App(models).mainloop()


if __name__ == "__main__":
    main()
