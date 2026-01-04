import gradio as gr
import joblib
import numpy as np
import pandas as pd

# 1. Kaydettiğimiz Modeli ve Scaler'ı Yükle
print("Model yükleniyor...")
# Dosya yollarını kendi projene göre 'models/...' veya '../models/...' olarak ayarlamayı unutma
model = joblib.load('models/heart_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# 2. Tahmin Fonksiyonu
def tahmin_et(age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal):
    # Girdiyi modele uygun hale getir
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
    
    # Scaler ile dönüştür (Fit değil, sadece transform!)
    input_data_scaled = scaler.transform(input_data)
    
    # Tahmin yap
    prediction = model.predict(input_data_scaled)
    # Olasılık değerini al (Sınıf 1 olma olasılığı)
    probability = model.predict_proba(input_data_scaled)[0][1]
    
    # Sonucu güzelleştir
    if prediction[0] == 1:
        return f"⚠️ RİSKLİ (Olasılık: %{probability*100:.1f})"
    else:
        return f"✅ SAĞLIKLI (Risk: %{probability*100:.1f})"

# 3. Arayüz Tasarımı (Veri Setine %100 Uyumlu)
arayuz = gr.Interface(
    fn=tahmin_et,
    inputs=[
        # Sayısal Değişkenler
        gr.Number(label="Yaş (age)"),
        
        # Kategorik (0 veya 1 olanlar - Radio uygundur)
        gr.Radio(choices=[0, 1], label="Cinsiyet (sex) [0: Kadın, 1: Erkek]"),
        
        # Kategorik (Çok seçenekli olanlar - Slider daha güvenli ve kolay)
        gr.Slider(minimum=0, maximum=3, step=1, label="Göğüs Ağrısı Tipi (cp) [0-3]"),
        
        gr.Number(label="Kan Basıncı (trestbps)"),
        gr.Number(label="Kolesterol (chol)"),
        
        gr.Radio(choices=[0, 1], label="Açlık Şekeri > 120 (fbs) [1: Evet, 0: Hayır]"),
        
        gr.Slider(minimum=0, maximum=2, step=1, label="EKG Sonucu (restecg) [0-2]"),
        
        gr.Number(label="Maksimum Nabız (thalach)"),
        
        gr.Radio(choices=[0, 1], label="Egzersiz Anjinası (exang) [1: Var, 0: Yok]"),
        
        gr.Number(label="ST Depresyonu (oldpeak)"),
        
        gr.Slider(minimum=0, maximum=2, step=1, label="Eğim (slope) [0-2]"),
        
        gr.Slider(minimum=0, maximum=4, step=1, label="Damar Sayısı (ca) [0-4]"),
        
        gr.Slider(minimum=0, maximum=3, step=1, label="Thal [0-3]")
    ],
    outputs="text",
    title="❤️ Kalp Hastalığı Risk Tahmini",
    description="Random Forest modeli kullanılarak geliştirilmiş, kişisel verilerinize dayalı risk analiz sistemi."
)

if __name__ == "__main__":
    arayuz.launch()