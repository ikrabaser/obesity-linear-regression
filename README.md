<div align="center">

# 📊 Obezite Veri Seti Üzerinde Lineer Regresyon

**BMI tahmini: basit, çoklu ve log dönüşümlü lineer regresyon. Normal denklemle sıfırdan çözüm ve sklearn karşılaştırması.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)

![Veri](https://img.shields.io/badge/veri-1000_×_7-blue)
![Test R²](https://img.shields.io/badge/çoklu_model_R²-0.9815-brightgreen)
![CV R²](https://img.shields.io/badge/5--katlı_CV_R²-0.983_±_0.004-brightgreen)

</div>

<table align="center">
  <tr>
    <td align="center"><h2>0.735</h2><sub>Model 1 · Basit<br>Test R²</sub></td>
    <td align="center"><h2>0.982</h2><sub>Model 2 · Çoklu<br>Test R²</sub></td>
    <td align="center"><h2>1.000</h2><sub>Model 3 · Log<br>Test R²</sub></td>
    <td align="center"><h2>3.6e-12</h2><sub>Normal denklem ↔ sklearn<br>en büyük katsayı farkı</sub></td>
  </tr>
</table>

<p align="center">
  <img src="grafikler/06_model_karsilastirma.png" alt="Üç modelin karşılaştırması" width="100%">
</p>

---

## 📑 İçindekiler

1. [Özet](#-1-özet)
2. [İş Akışı](#-2-iş-akışı)
3. [Veri Seti](#-3-veri-seti)
4. [Yöntem](#-4-yöntem)
5. [Normal Denklem ile Çözüm (Adım Adım)](#-5-normal-denklem-ile-çözüm-adım-adım)
6. [Sonuçlar](#-6-sonuçlar)
7. [Tartışma](#-7-tartışma)
8. [Sınırlılıklar ve Sonraki Adımlar](#-8-sınırlılıklar-ve-sonraki-adımlar)
9. [Çalıştırma](#-9-çalıştırma)
10. [Proje Yapısı](#-10-proje-yapısı)

---

## 📝 1. Özet

| Model | Denklem | Test R² | MAE | RMSE |
|:--|:--|:-:|:-:|:-:|
| 🔹 **1. Basit regresyon** | `BMI ~ Weight` | 0.7350 | 2.356 | 3.137 |
| 🔷 **2. Çoklu regresyon** | `BMI ~ Age + Gender + Height + Weight + PAL` | **0.9815** | 0.510 | 0.829 |
| 💎 **3. Log dönüşümlü** | `log(BMI) ~ log(Weight) + log(Height)` | **1.0000** | 0.000 | 0.000 |

> [!NOTE]
> **Öne çıkan bulgular**
> - BMI'yı belirleyen değişkenler **kilo (Weight)** ve **boy (Height)**. Yaş, cinsiyet ve fiziksel aktivite seviyesinin katkısı yok denecek kadar az.
> - Normal denklemle hesaplanan katsayılar sklearn ile birebir aynı çıktı.
> - Log dönüşümlü model, BMI formülündeki teorik katsayıları (`+1` ve `−2`) birebir buluyor.

---

## 🔄 2. İş Akışı

```mermaid
flowchart LR
    A[(obesity_data.csv<br/>1000 × 7)] --> B[Ön işleme<br/>Gender → 0/1]
    B --> C[Eğitim / Test<br/>%80 / %20]
    C --> D1[Model 1<br/>BMI ~ Weight]
    C --> D2[Model 2<br/>Çoklu regresyon]
    C --> D3[Model 3<br/>log dönüşümü]
    D2 --> E1[sklearn]
    D2 --> E2[Normal denklem<br/>β = XᵀX⁻¹Xᵀy]
    E1 <-. karşılaştır .-> E2
    D1 & E1 & D3 --> F[Metrikler<br/>R², MAE, RMSE, CV]
    F --> G[📈 Grafikler + 📄 Rapor]
```

---

## 🗂️ 3. Veri Seti

**Boyut:** 1000 satır × 7 sütun  ·  **Eksik değer:** yok ✅

| Sütun | Tür | Açıklama |
|:--|:--|:--|
| `Age` | Sayısal | Yaş (18–79) |
| `Gender` | Kategorik | `Male` / `Female`. Modelde `Gender_Male` = 1/0 olarak kodlandı |
| `Height` | Sayısal | Boy (cm) |
| `Weight` | Sayısal | Kilo (kg) |
| `BMI` | Sayısal | Vücut Kitle İndeksi. 🎯 **Hedef değişken** |
| `PhysicalActivityLevel` | Sıralı (1–4) | Fiziksel aktivite seviyesi |
| `ObesityCategory` | Kategorik | Underweight / Normal weight / Overweight / Obese |

<p align="center">
  <img src="grafikler/04_veri_dagilimi.png" alt="BMI dağılımı ve obezite kategorileri" width="100%">
</p>

<details>
<summary><b>📋 Tanımlayıcı istatistikler (tıkla)</b></summary>

<br>

| | Age | Height | Weight | BMI | PhysicalActivityLevel |
|:--|:-:|:-:|:-:|:-:|:-:|
| Ortalama | 49.86 | 170.05 | 71.21 | 24.89 | 2.53 |
| Std. sapma | 18.11 | 10.31 | 15.51 | 6.19 | 1.12 |
| Min | 18 | 136.12 | 26.07 | 8.47 | 1 |
| Medyan | 50 | 169.80 | 71.93 | 24.70 | 3 |
| Max | 79 | 201.42 | 118.91 | 50.79 | 4 |

| Kategori | Kişi sayısı | Oran |
|:--|:-:|:-:|
| Normal weight | 371 | %37.1 |
| Overweight | 295 | %29.5 |
| Obese | 191 | %19.1 |
| Underweight | 143 | %14.3 |

</details>

### Korelasyonlar

<table>
  <tr>
    <td width="55%"><img src="grafikler/01_korelasyon.png" alt="Korelasyon matrisi"></td>
    <td width="45%">

**BMI ile Pearson korelasyonu**

| Değişken | r |
|:--|:-:|
| Weight | 🟥 **+0.861** |
| PhysicalActivityLevel | +0.038 |
| Gender_Male | −0.035 |
| Age | −0.060 |
| Height | 🟦 **−0.477** |

Girdi değişkenleri birbiriyle neredeyse ilişkisiz (\|r\| < 0.1). Bu yüzden **çoklu doğrusal bağlantı (multicollinearity) sorunu yok.**

</td>
  </tr>
</table>

---

## ⚙️ 4. Yöntem

### 4.1 Ön işleme
- `Gender` sütunu ikili değişkene çevrildi: `Gender_Male = 1` (erkek), `0` (kadın).
- Veri **%80 eğitim (800)** ve **%20 test (200)** olarak bölündü (`random_state = 42`).

### 4.2 Lineer regresyon modeli

Çoklu lineer regresyonda hedef, girdilerin doğrusal bir birleşimi olarak modellenir:

$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p$$

Katsayılar, **hata kareleri toplamını (SSE)** en küçük yapacak şekilde seçilir:

$$SSE = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

### 4.3 Kurulan modeller

| # | Model | Amaç |
|:-:|:--|:--|
| 1 | `BMI ~ Weight` | Tek değişkenin açıklama gücünü görmek |
| 2 | `BMI ~ Age + Gender_Male + Height + Weight + PhysicalActivityLevel` | Tüm değişkenlerle tahmin yapmak |
| 3 | `log(BMI) ~ log(Weight) + log(Height)` | BMI formülündeki doğrusal olmayan yapıyı doğrusallaştırmak |

### 4.4 Değerlendirme metrikleri

| Metrik | Formül | Anlamı |
|:--|:--|:--|
| R² | $1 - \dfrac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Varyansın açıklanan oranı |
| Düzeltilmiş R² | $1 - (1 - R^2)\dfrac{n - 1}{n - p - 1}$ | Değişken sayısına göre cezalandırılmış R² |
| MAE | $\dfrac{1}{n}\sum \lvert y_i - \hat{y}_i \rvert$ | Ortalama mutlak hata (BMI birimi) |
| RMSE | $\sqrt{\dfrac{1}{n}\sum (y_i - \hat{y}_i)^2}$ | Büyük hataları daha çok cezalandırır |

Bunlara ek olarak **5 katlı çapraz doğrulama** (K-Fold, karıştırmalı) yapıldı.

---

## 🧮 5. Normal Denklem ile Çözüm (Adım Adım)

> [!TIP]
> Normal denklem, lineer regresyonun **kapalı form** çözümüdür. Gradyan inişi gibi iteratif bir yönteme gerek kalmadan, katsayılar tek bir matris işlemiyle bulunur.

**Adım 1: Tasarım matrisini kur.** Her satırın başına kesişim terimi ($\beta_0$) için `1` eklenir:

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

**Adım 2: SSE'nin β'ya göre türevini sıfıra eşitle.**

$$SSE(\beta) = (y - X\beta)^T (y - X\beta)$$

$$\frac{\partial SSE}{\partial \beta} = -2X^T(y - X\beta) = 0 \;\Rightarrow\; X^T X \beta = X^T y$$

**Adım 3: β'yı çöz.**

$$\boxed{\beta = (X^T X)^{-1} X^T y}$$

Kodda `np.linalg.inv` yerine sayısal olarak daha kararlı olan `np.linalg.solve(XᵀX, Xᵀy)` kullanıldı.

**Adım 4: sklearn ile karşılaştır.**

| Katsayı | Normal denklem | sklearn | |
|:--|--:|--:|:-:|
| β₀ (kesişim) | 50.000215 | 50.000215 | ✅ |
| Age | 0.000736 | 0.000736 | ✅ |
| Gender_Male | 0.046310 | 0.046310 | ✅ |
| Height | −0.293136 | −0.293136 | ✅ |
| Weight | 0.347998 | 0.347998 | ✅ |
| PhysicalActivityLevel | −0.039055 | −0.039055 | ✅ |

En büyük fark: **3.61 × 10⁻¹²**. İki yöntem aynı sonucu veriyor.

**Adım 5: Örnek tahmin.** Test setinin ilk satırı: 42 yaşında erkek, boy 196.29 cm, kilo 97.64 kg, aktivite seviyesi 2.

$$
\begin{aligned}
\widehat{\text{BMI}} &= 50.0002 + (0.0007 \times 42) + (0.0463 \times 1) + (-0.2931 \times 196.29) + (0.3480 \times 97.64) + (-0.0391 \times 2) \\
&= 26.4367
\end{aligned}
$$

| Tahmin | Gerçek | Hata |
|:-:|:-:|:-:|
| 26.44 | 25.34 | 1.10 |

---

## 📈 6. Sonuçlar

### 6.1 Model 1: Basit regresyon

$$\widehat{\text{BMI}} = 0.2556 + 0.3459 \times \text{Weight}$$

<p align="center">
  <img src="grafikler/02_basit_regresyon.png" alt="Basit regresyon" width="75%">
</p>

Kilo tek başına BMI varyansının yaklaşık **%73.5**'ini açıklıyor. Kalan kısmın büyük bölümü boydan geliyor. Aynı kilodaki uzun ve kısa kişiler doğrunun altında ve üstünde dağılıyor.

### 6.2 Model 2: Çoklu regresyon

$$\widehat{\text{BMI}} = 50.00 + 0.0007\,\text{Age} + 0.0463\,\text{Gender} - 0.2931\,\text{Height} + 0.3480\,\text{Weight} - 0.0391\,\text{PAL}$$

<table>
  <tr>
    <td width="55%"><img src="grafikler/05_katsayilar.png" alt="Standartlaştırılmış katsayılar"></td>
    <td width="45%">

| Değişken | β | Std. β |
|:--|--:|--:|
| Weight | +0.3480 | **+5.390** |
| Height | −0.2931 | **−3.042** |
| Aktivite | −0.0391 | −0.043 |
| Gender | +0.0463 | +0.023 |
| Age | +0.0007 | +0.013 |

- **+1 kg** → BMI ≈ **+0.35**
- **+1 cm** → BMI ≈ **−0.29**

Standartlaştırılmış katsayılar ölçek farkını ortadan kaldırır, bu yüzden değişkenlerin etkisi doğrudan karşılaştırılabilir.

</td>
  </tr>
</table>

| | R² | Düzeltilmiş R² | MAE | RMSE |
|:--|:-:|:-:|:-:|:-:|
| Eğitim | 0.9835 | – | 0.501 | 0.799 |
| Test | 0.9815 | 0.9810 | 0.510 | 0.829 |

**5 katlı çapraz doğrulama R²:**

| Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 | **Ortalama** |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 0.9815 | 0.9804 | 0.9773 | 0.9861 | 0.9887 | **0.9828 ± 0.0041** |

Eğitim ve test skorları birbirine çok yakın, katlar arasındaki sapma da küçük. Dolayısıyla modelde **aşırı öğrenme (overfitting) yok.**

<p align="center">
  <img src="grafikler/03_coklu_regresyon.png" alt="Çoklu regresyon: gerçek vs tahmin ve artıklar" width="100%">
</p>

> [!WARNING]
> Artık grafiğindeki **U şekli** önemli bir işaret. Model düşük ve yüksek BMI'larda olduğundan küçük, ortada olduğundan büyük tahmin yapıyor. Yani gerçek ilişki doğrusal değil. Model 3 bu sorunu çözüyor.

### 6.3 Model 3: Log dönüşümlü regresyon

BMI'nın tanımı ve logaritması:

$$\text{BMI} = \frac{\text{Weight}}{(\text{Height}/100)^2} \quad\Longrightarrow\quad \log(\text{BMI}) = \log(10000) + 1 \cdot \log(\text{Weight}) - 2 \cdot \log(\text{Height})$$

| | β₀ | log(Weight) | log(Height) |
|:--|:-:|:-:|:-:|
| 🤖 Modelin bulduğu | 9.2103 | 1.0000 | −2.0000 |
| 📐 Teorik değer | 9.2103 | 1.0000 | −2.0000 |

Test R² = **1.0000**. Model formülü birebir geri keşfediyor.

### 6.4 Karşılaştırma

<p align="center">
  <img src="grafikler/07_metrikler.png" alt="Model metrikleri" width="85%">
</p>

---

## 💬 7. Tartışma

| | Bulgu | Açıklama |
|:-:|:--|:--|
| 1️⃣ | **Kilo ve boy belirleyici** | Korelasyon tablosu ve standartlaştırılmış katsayılar aynı sonuca işaret ediyor. Diğer üç değişkenin BMI'ya anlamlı bir katkısı yok. |
| 2️⃣ | **Artıklarda U şekli var** | BMI kiloyla doğrusal ama boyun karesiyle **ters orantılı**. Düz bir yüzey bu eğriliği tam yakalayamıyor. |
| 3️⃣ | **Log dönüşümü problemi çözüyor** | Çarpımsal ilişki logaritmayla toplamsal hale geliyor. Bu sayede lineer regresyon formülü tam olarak buluyor. |
| 4️⃣ | **Yüksek R² yanıltıcı olabilir** | BMI doğrudan kilo ve boydan hesaplandığı için bu bir *tahmin* probleminden çok *formül keşfi* problemi. |

> [!IMPORTANT]
> %98'lik R² modelin "iyi" olduğunu değil, hedefin girdilerden **türetildiğini** gösteriyor. Gerçek bir tahmin problemi için aşağıdaki sonraki adımlara bakılabilir.

---

## 🔭 8. Sınırlılıklar ve Sonraki Adımlar

- [ ] **Hedef sızıntısı (target leakage):** BMI, Weight ve Height'tan türetildiği için girdilerle hedef arasında tanımsal bir bağ var.
- [ ] **Sınıflandırma:** BMI'yı girdilerden çıkarıp `ObesityCategory` için **lojistik regresyon** veya karar ağacı
- [ ] **Kilo tahmini:** Boy ve BMI kullanılmadan, yaş, cinsiyet ve aktivite ile kilo tahmini
- [ ] **Varsayım testleri:** Artıkların normalliği için Q-Q grafiği, eşit varyanslılık için Breusch-Pagan testi

---

## 🚀 9. Çalıştırma

```bash
pip install pandas numpy scikit-learn matplotlib
python obezite_lineer_regresyon.py
```

Script konsola tüm ara sonuçları yazdırır ([`cikti.txt`](cikti.txt)) ve 7 grafiği `grafikler/` klasörüne kaydeder.

<details>
<summary><b>🖥️ Örnek konsol çıktısı (tıkla)</b></summary>

```text
======================================================================
4. MODEL 2 – ÇOKLU LİNEER REGRESYON (sklearn)
======================================================================
Kesişim (β0): 50.0002
              Özellik  Katsayı (β)  Standart β
                  Age       0.0007      0.0133
          Gender_Male       0.0463      0.0231
               Height      -0.2931     -3.0418
               Weight       0.3480      5.3898
PhysicalActivityLevel      -0.0391     -0.0434
Eğitim                       R² = 0.9835 | MAE = 0.501 | RMSE = 0.799
Test                         R² = 0.9815 | MAE = 0.510 | RMSE = 0.829
Düzeltilmiş R² (test): 0.9810
5-katlı CV R²: [0.9815 0.9804 0.9773 0.9861 0.9887] → ortalama 0.9828 ± 0.0041
```

</details>

---

## 📁 10. Proje Yapısı

```
obesity-linear-regression/
├── 🐍 obezite_lineer_regresyon.py   # Tüm analiz: EDA, 3 model, normal denklem, grafikler
├── 📄 obesity_data.csv              # Veri seti (1000 × 7)
├── 📝 cikti.txt                     # Scriptin konsol çıktısı
├── 📂 grafikler/
│   ├── 01_korelasyon.png            # Korelasyon matrisi
│   ├── 02_basit_regresyon.png       # Model 1: BMI ~ Weight
│   ├── 03_coklu_regresyon.png       # Model 2: gerçek vs tahmin + artıklar
│   ├── 04_veri_dagilimi.png         # BMI histogramı + kategori sayıları
│   ├── 05_katsayilar.png            # Standartlaştırılmış katsayılar
│   ├── 06_model_karsilastirma.png   # Üç modelin tahminleri yan yana
│   └── 07_metrikler.png             # R² ve RMSE karşılaştırması
└── 📘 README.md
```

---

<div align="center">

**Hazırlayan:** Leyla İkra Başer

</div>
