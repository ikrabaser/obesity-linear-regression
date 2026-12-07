# Obezite Veri Seti Üzerinde Lineer Regresyon

Bu projede 1000 kişilik bir obezite veri setinde **Vücut Kitle İndeksi (BMI)** lineer regresyonla tahmin ediliyor. Üç model kuruldu: basit regresyon, çoklu regresyon ve log dönüşümlü regresyon. Çoklu model hem `scikit-learn` ile hem de **normal denklemle sıfırdan** çözüldü ve iki sonuç karşılaştırıldı.

---

## İçindekiler

1. [Özet](#1-özet)
2. [Veri Seti](#2-veri-seti)
3. [Yöntem](#3-yöntem)
4. [Normal Denklem ile Çözüm (Adım Adım)](#4-normal-denklem-ile-çözüm-adım-adım)
5. [Sonuçlar](#5-sonuçlar)
6. [Grafikler](#6-grafikler)
7. [Tartışma](#7-tartışma)
8. [Sınırlılıklar ve Sonraki Adımlar](#8-sınırlılıklar-ve-sonraki-adımlar)
9. [Çalıştırma](#9-çalıştırma)
10. [Proje Yapısı](#10-proje-yapısı)

---

## 1. Özet

| Model | Denklem | Test R² | MAE | RMSE |
|---|---|---|---|---|
| 1. Basit regresyon | `BMI ~ Weight` | 0.7350 | 2.356 | 3.137 |
| 2. Çoklu regresyon | `BMI ~ Age + Gender + Height + Weight + PhysicalActivityLevel` | **0.9815** | 0.510 | 0.829 |
| 3. Log dönüşümlü | `log(BMI) ~ log(Weight) + log(Height)` | **1.0000** | 0.000 | 0.000 |

- BMI'yı belirleyen değişkenler **kilo (Weight)** ve **boy (Height)**. Yaş, cinsiyet ve fiziksel aktivite seviyesinin katkısı yok denecek kadar az.
- Normal denklemle elde edilen katsayılar sklearn ile birebir aynı çıktı (en büyük fark `3.61e-12`).
- BMI tanım gereği `Weight / Height²` formülüyle hesaplanıyor. Bu yüzden log dönüşümüyle ilişki tam doğrusal hale geliyor ve model teorik katsayıları (`+1`, `−2`) birebir buluyor.

---

## 2. Veri Seti

**Boyut:** 1000 satır × 7 sütun. **Eksik değer:** yok.

| Sütun | Tür | Açıklama |
|---|---|---|
| `Age` | Sayısal | Yaş (18–79) |
| `Gender` | Kategorik | `Male` / `Female` (modelde `Gender_Male` = 1/0 olarak kodlandı) |
| `Height` | Sayısal | Boy (cm) |
| `Weight` | Sayısal | Kilo (kg) |
| `BMI` | Sayısal | Vücut Kitle İndeksi. **Hedef değişken** |
| `PhysicalActivityLevel` | Sıralı (1–4) | Fiziksel aktivite seviyesi |
| `ObesityCategory` | Kategorik | Underweight / Normal weight / Overweight / Obese |

### Tanımlayıcı istatistikler

| | Age | Height | Weight | BMI | PhysicalActivityLevel |
|---|---|---|---|---|---|
| Ortalama | 49.86 | 170.05 | 71.21 | 24.89 | 2.53 |
| Std. sapma | 18.11 | 10.31 | 15.51 | 6.19 | 1.12 |
| Min | 18 | 136.12 | 26.07 | 8.47 | 1 |
| Medyan | 50 | 169.80 | 71.93 | 24.70 | 3 |
| Max | 79 | 201.42 | 118.91 | 50.79 | 4 |

### Obezite kategorileri

| Kategori | Kişi sayısı | Oran |
|---|---|---|
| Normal weight | 371 | %37.1 |
| Overweight | 295 | %29.5 |
| Obese | 191 | %19.1 |
| Underweight | 143 | %14.3 |

### BMI ile korelasyonlar

| Değişken | Pearson r |
|---|---|
| Weight | **+0.861** |
| PhysicalActivityLevel | +0.038 |
| Gender_Male | −0.035 |
| Age | −0.060 |
| Height | **−0.477** |

---

## 3. Yöntem

### 3.1 Ön işleme
- `Gender` sütunu ikili değişkene çevrildi: `Gender_Male = 1` (erkek), `0` (kadın).
- Veri **%80 eğitim (800)** ve **%20 test (200)** olarak bölündü (`random_state = 42`).

### 3.2 Lineer regresyon modeli

Çoklu lineer regresyonda hedef, girdilerin doğrusal bir birleşimi olarak modellenir:

$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p$$

Katsayılar, **hata kareleri toplamını (SSE)** en küçük yapacak şekilde seçilir:

$$SSE = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

### 3.3 Kurulan modeller

| # | Model | Amaç |
|---|---|---|
| 1 | `BMI ~ Weight` | Tek değişkenin açıklama gücünü görmek |
| 2 | `BMI ~ Age + Gender_Male + Height + Weight + PhysicalActivityLevel` | Tüm değişkenlerle tahmin yapmak |
| 3 | `log(BMI) ~ log(Weight) + log(Height)` | BMI formülündeki doğrusal olmayan yapıyı doğrusallaştırmak |

### 3.4 Değerlendirme metrikleri

| Metrik | Formül | Anlamı |
|---|---|---|
| R² | $1 - \dfrac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Varyansın açıklanan oranı |
| Düzeltilmiş R² | $1 - (1 - R^2)\dfrac{n - 1}{n - p - 1}$ | Değişken sayısına göre cezalandırılmış R² |
| MAE | $\dfrac{1}{n}\sum \lvert y_i - \hat{y}_i \rvert$ | Ortalama mutlak hata (BMI birimi) |
| RMSE | $\sqrt{\dfrac{1}{n}\sum (y_i - \hat{y}_i)^2}$ | Büyük hataları daha çok cezalandırır |

Bunlara ek olarak **5 katlı çapraz doğrulama** (K-Fold, karıştırmalı) yapıldı.

---

## 4. Normal Denklem ile Çözüm (Adım Adım)

### Adım 1: Tasarım matrisini kur
Her satırın başına kesişim terimi ($\beta_0$) için `1` eklenir:

$$
X = \begin{bmatrix}
1 & \text{Age}_1 & \text{Gender}_1 & \text{Height}_1 & \text{Weight}_1 & \text{PAL}_1 \\
1 & \text{Age}_2 & \text{Gender}_2 & \text{Height}_2 & \text{Weight}_2 & \text{PAL}_2 \\
\vdots & \vdots & \vdots & \vdots & \vdots & \vdots \\
1 & \text{Age}_n & \text{Gender}_n & \text{Height}_n & \text{Weight}_n & \text{PAL}_n
\end{bmatrix}_{800 \times 6}
\qquad
y = \begin{bmatrix} \text{BMI}_1 \\ \vdots \\ \text{BMI}_n \end{bmatrix}
$$

### Adım 2: SSE'nin türevini sıfıra eşitle

$$SSE(\beta) = (y - X\beta)^T (y - X\beta)$$

$$\frac{\partial SSE}{\partial \beta} = -2X^T(y - X\beta) = 0 \;\Rightarrow\; X^T X \beta = X^T y$$

### Adım 3: β'yı çöz

$$\boxed{\beta = (X^T X)^{-1} X^T y}$$

Kodda `np.linalg.inv` yerine sayısal olarak daha kararlı olan `np.linalg.solve(XᵀX, Xᵀy)` kullanıldı.

### Adım 4: sklearn ile karşılaştır

| Katsayı | Normal denklem | sklearn |
|---|---|---|
| β₀ (kesişim) | 50.000215 | 50.000215 |
| Age | 0.000736 | 0.000736 |
| Gender_Male | 0.046310 | 0.046310 |
| Height | −0.293136 | −0.293136 |
| Weight | 0.347998 | 0.347998 |
| PhysicalActivityLevel | −0.039055 | −0.039055 |

En büyük fark: **3.61 × 10⁻¹²**. İki yöntem aynı sonucu veriyor.

### Adım 5: Örnek tahmin

Test setinin ilk satırı: 42 yaşında erkek, boy 196.29 cm, kilo 97.64 kg, aktivite seviyesi 2.

$$
\begin{aligned}
\widehat{\text{BMI}} &= 50.0002 + (0.0007 \times 42) + (0.0463 \times 1) + (-0.2931 \times 196.29) + (0.3480 \times 97.64) + (-0.0391 \times 2) \\
&= 26.4367
\end{aligned}
$$

Gerçek BMI: **25.3402**, hata: **1.10**

---

## 5. Sonuçlar

### 5.1 Model 1: Basit regresyon

$$\widehat{\text{BMI}} = 0.2556 + 0.3459 \times \text{Weight}$$

| | R² | MAE | RMSE |
|---|---|---|---|
| Test | 0.7350 | 2.356 | 3.137 |

Kilo tek başına BMI varyansının yaklaşık **%73.5**'ini açıklıyor. Kalan kısmın büyük bölümü boydan geliyor.

### 5.2 Model 2: Çoklu regresyon

$$\widehat{\text{BMI}} = 50.00 + 0.0007\,\text{Age} + 0.0463\,\text{Gender} - 0.2931\,\text{Height} + 0.3480\,\text{Weight} - 0.0391\,\text{PAL}$$

| Değişken | Katsayı (β) | Standartlaştırılmış β | Yorum |
|---|---|---|---|
| Weight | +0.3480 | **+5.390** | 1 kg artış BMI'yı ≈ 0.35 artırır |
| Height | −0.2931 | **−3.042** | 1 cm artış BMI'yı ≈ 0.29 azaltır |
| PhysicalActivityLevel | −0.0391 | −0.043 | İhmal edilebilir |
| Gender_Male | +0.0463 | +0.023 | İhmal edilebilir |
| Age | +0.0007 | +0.013 | İhmal edilebilir |

> Standartlaştırılmış katsayılar değişkenlerin ölçek farkını ortadan kaldırır. Bu sayede hangi değişkenin daha etkili olduğu doğrudan karşılaştırılabilir.

| | R² | Düzeltilmiş R² | MAE | RMSE |
|---|---|---|---|---|
| Eğitim | 0.9835 | – | 0.501 | 0.799 |
| Test | 0.9815 | 0.9810 | 0.510 | 0.829 |

**5 katlı çapraz doğrulama R²:** `0.9815, 0.9804, 0.9773, 0.9861, 0.9887` → **ortalama 0.9828 ± 0.0041**

Eğitim ve test skorları birbirine çok yakın. Katlar arasındaki sapma da küçük. Dolayısıyla modelde aşırı öğrenme (overfitting) yok.

### 5.3 Model 3: Log dönüşümlü regresyon

BMI'nın tanımı:

$$\text{BMI} = \frac{\text{Weight}}{(\text{Height}/100)^2}$$

İki tarafın logaritması alınırsa:

$$\log(\text{BMI}) = \log(10000) + 1 \cdot \log(\text{Weight}) - 2 \cdot \log(\text{Height})$$

| | β₀ | log(Weight) | log(Height) |
|---|---|---|---|
| Modelin bulduğu | 9.2103 | 1.0000 | −2.0000 |
| Teorik değer | 9.2103 | 1.0000 | −2.0000 |

Test R² = **1.0000**. Model formülü birebir geri keşfediyor.

---

## 6. Grafikler

### Korelasyon matrisi
![Korelasyon matrisi](grafikler/01_korelasyon.png)

### Basit regresyon: BMI ~ Weight
![Basit regresyon](grafikler/02_basit_regresyon.png)

### Çoklu regresyon: gerçek vs tahmin ve artık grafiği
![Çoklu regresyon](grafikler/03_coklu_regresyon.png)

---

## 7. Tartışma

1. **Kilo ve boy belirleyici.** Korelasyon tablosu ve standartlaştırılmış katsayılar aynı sonuca işaret ediyor. Diğer üç değişkenin BMI'ya anlamlı bir katkısı yok.
2. **Artıklarda U şekli var.** Çoklu modelin artık grafiğinde düşük ve yüksek BMI değerlerinde pozitif, ortada negatif artıklar görülüyor. Bu, gerçek ilişkinin doğrusal olmadığını gösteriyor. BMI, kiloyla doğrusal ama boyun karesiyle **ters orantılı**.
3. **Log dönüşümü problemi çözüyor.** Çarpımsal ilişki logaritmayla toplamsal hale geliyor. Bu sayede lineer regresyon formülü tam olarak buluyor.
4. **Yüksek R² yanıltıcı olabilir.** BMI doğrudan kilo ve boydan hesaplandığı için bu bir *tahmin* probleminden çok *formül keşfi* problemi. %98'lik R² modelin "iyi" olduğunu değil, hedefin girdilerden türetildiğini gösteriyor.

---

## 8. Sınırlılıklar ve Sonraki Adımlar

- **Hedef sızıntısı (target leakage):** BMI, Weight ve Height'tan türetildiği için girdilerle hedef arasında tanımsal bir bağ var.
- **Daha anlamlı problemler:**
  - BMI'yı girdilerden çıkarıp `ObesityCategory` için **lojistik regresyon** veya karar ağacı ile sınıflandırma
  - Boy ve BMI kullanılmadan, yaş, cinsiyet ve aktivite ile **kilo tahmini**
- **Model varsayımları:** Artıkların normalliği ve eşit varyanslılığı (homoskedastisite) için Q-Q grafiği ve Breusch-Pagan testi eklenebilir.

---

## 9. Çalıştırma

```bash
pip install pandas numpy scikit-learn matplotlib
python obezite_lineer_regresyon.py
```

Script konsola tüm ara sonuçları yazdırır (bkz. [`cikti.txt`](cikti.txt)) ve grafikleri `grafikler/` klasörüne kaydeder.

---

## 10. Proje Yapısı

```
obesity-linear-regression/
├── obezite_lineer_regresyon.py   # Tüm analiz: EDA, 3 model, normal denklem, grafikler
├── obesity_data.csv              # Veri seti (1000 × 7)
├── cikti.txt                     # Scriptin konsol çıktısı
├── grafikler/
│   ├── 01_korelasyon.png
│   ├── 02_basit_regresyon.png
│   └── 03_coklu_regresyon.png
└── README.md
```

---

**Hazırlayan:** Leyla İkra Başer
