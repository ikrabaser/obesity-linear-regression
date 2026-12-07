"""
Obezite Veri Seti Üzerinde Lineer Regresyon
===========================================

Hedef değişken : BMI (Vücut Kitle İndeksi)
Girdiler       : Age, Gender, Height, Weight, PhysicalActivityLevel

Üç model kuruluyor:
  1) Basit lineer regresyon      : BMI ~ Weight
  2) Çoklu lineer regresyon      : BMI ~ Age + Gender + Height + Weight + PhysicalActivityLevel
     - sklearn ile ve normal denklemle (sıfırdan) çözülüp karşılaştırılıyor
  3) Log dönüşümlü regresyon     : log(BMI) ~ log(Weight) + log(Height)
     - BMI = Weight / (Height/100)^2 olduğu için log alınca ilişki tam doğrusal olur

Çalıştırma:
    pip install pandas numpy scikit-learn matplotlib
    python obezite_lineer_regresyon.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pencere açmadan PNG kaydet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

KLASOR = Path(__file__).resolve().parent
VERI = KLASOR / "obesity_data.csv"
CIKTI = KLASOR / "grafikler"
CIKTI.mkdir(exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Grafik stili: tüm grafikler aynı renk ve çizgi kurallarını kullanır
# ---------------------------------------------------------------------------
MAVI = "#257de0"        # ana seri rengi
KIRMIZI = "#ec4647"     # pozitif kutup (ıraksak skala)
YAZI = "#191919"
YAZI_IKINCIL = "#666666"
IZGARA = "#e6e6e6"
REFERANS = "#9c9c9c"    # y = x, eşik çizgileri gibi yardımcı çizgiler

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#c8c8c8",
    "axes.labelcolor": YAZI_IKINCIL,
    "axes.titlecolor": YAZI,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": IZGARA,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": YAZI_IKINCIL,
    "ytick.color": YAZI_IKINCIL,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

# Iraksak renk skalası: mavi (negatif) - gri (sıfır) - kırmızı (pozitif)
IRAKSAK = LinearSegmentedColormap.from_list("iraksak", ["#0f4a96", MAVI, "#efefef", KIRMIZI, "#a82526"])

NOKTA = dict(s=28, color=MAVI, alpha=0.75, edgecolor="white", linewidth=0.6)


def kaydet(fig, ad: str) -> None:
    fig.savefig(CIKTI / ad)
    plt.close(fig)


def baslik(metin: str) -> None:
    print("\n" + "=" * 70)
    print(metin)
    print("=" * 70)


def metrikler(y_gercek, y_tahmin) -> dict:
    return {
        "R2": r2_score(y_gercek, y_tahmin),
        "MAE": mean_absolute_error(y_gercek, y_tahmin),
        "RMSE": np.sqrt(mean_squared_error(y_gercek, y_tahmin)),
    }


def metrik_yazdir(ad: str, m: dict) -> None:
    print(f"{ad:<28} R² = {m['R2']:.4f} | MAE = {m['MAE']:.3f} | RMSE = {m['RMSE']:.3f}")


def gercek_tahmin_ciz(ax, y_gercek, y_tahmin, baslik_metni: str) -> None:
    lim = [min(y_gercek.min(), y_tahmin.min()) - 1, max(y_gercek.max(), y_tahmin.max()) + 1]
    ax.plot(lim, lim, color=REFERANS, linestyle="--", linewidth=1.5, label="Mükemmel tahmin (y = x)")
    ax.scatter(y_gercek, y_tahmin, **NOKTA)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Gerçek BMI")
    ax.set_ylabel("Tahmin BMI")
    ax.set_title(baslik_metni)


# ---------------------------------------------------------------------------
# 1. Veri yükleme ve keşif
# ---------------------------------------------------------------------------
baslik("1. VERİ SETİ")
df = pd.read_csv(VERI)
print(f"Boyut: {df.shape[0]} satır, {df.shape[1]} sütun")
print(f"Eksik değer: {int(df.isna().sum().sum())}")
print("\nİlk 5 satır:")
print(df.head().to_string())
print("\nSayısal özet:")
print(df.describe().round(2).to_string())
print("\nObezite kategorileri:")
print(df["ObesityCategory"].value_counts().to_string())

# Kategorik değişkeni sayıya çevir: Male = 1, Female = 0
df["Gender_Male"] = (df["Gender"] == "Male").astype(int)

OZELLIKLER = ["Age", "Gender_Male", "Height", "Weight", "PhysicalActivityLevel"]
HEDEF = "BMI"

print("\nBMI ile korelasyonlar:")
korelasyon = df[OZELLIKLER + [HEDEF]].corr()
print(korelasyon[HEDEF].drop(HEDEF).sort_values(ascending=False).round(3).to_string())

# Grafik: korelasyon matrisi
etiketler = ["Age", "Gender", "Height", "Weight", "Aktivite", "BMI"]
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(korelasyon, cmap=IRAKSAK, vmin=-1, vmax=1)
ax.grid(False)
ax.set_xticks(range(len(korelasyon)), etiketler)
ax.set_yticks(range(len(korelasyon)), etiketler)
ax.tick_params(length=0)
for kenar in ax.spines.values():
    kenar.set_visible(False)
for i in range(len(korelasyon)):
    for j in range(len(korelasyon)):
        deger = korelasyon.iloc[i, j]
        renk = "white" if abs(deger) > 0.6 else YAZI  # koyu hücrede okunur olsun
        ax.text(j, i, f"{deger:.2f}", ha="center", va="center", fontsize=9, color=renk)
cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.outline.set_visible(False)
cbar.ax.tick_params(colors=YAZI_IKINCIL, labelsize=8)
ax.set_title("Korelasyon matrisi\nBMI'yı belirleyen iki değişken: Weight (+0.86) ve Height (−0.48)", fontsize=11)
kaydet(fig, "01_korelasyon.png")

# Grafik: BMI dağılımı ve kategori sayıları
SIRA = ["Underweight", "Normal weight", "Overweight", "Obese"]
SIRA_TR = ["Zayıf", "Normal", "Fazla kilolu", "Obez"]
sayilar = df["ObesityCategory"].value_counts().reindex(SIRA)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
frekans, _, _ = ax.hist(df["BMI"], bins=35, color=MAVI, edgecolor="white", linewidth=0.8)
tepe = frekans.max()
ax.set_ylim(0, tepe * 1.18)
for esik, ad in [(18.5, "18.5"), (25, "25"), (30, "30")]:
    ax.axvline(esik, color=REFERANS, linestyle="--", linewidth=1.2)
    ax.text(esik, tepe * 1.1, f" {ad}", color=YAZI_IKINCIL, fontsize=9, ha="left", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set_xlabel("BMI")
ax.set_ylabel("Kişi sayısı")
ax.set_title("BMI dağılımı (kesikli çizgiler: WHO kategori eşikleri)")
ax.grid(axis="x", visible=False)

ax = axes[1]
cubuklar = ax.barh(SIRA_TR[::-1], sayilar.values[::-1], color=MAVI, height=0.6)
for c, n in zip(cubuklar, sayilar.values[::-1]):
    ax.text(c.get_width() + 6, c.get_y() + c.get_height() / 2, f"{n}  (%{n / len(df) * 100:.1f})",
            va="center", fontsize=9, color=YAZI)
ax.set_xlim(0, sayilar.max() * 1.35)
ax.set_xlabel("Kişi sayısı")
ax.set_title("Obezite kategorileri")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
kaydet(fig, "04_veri_dagilimi.png")

# ---------------------------------------------------------------------------
# 2. Eğitim / test ayrımı (%80 / %20)
# ---------------------------------------------------------------------------
X = df[OZELLIKLER]
y = df[HEDEF]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
baslik("2. EĞİTİM / TEST AYRIMI")
print(f"Eğitim: {len(X_train)} örnek | Test: {len(X_test)} örnek")

# ---------------------------------------------------------------------------
# 3. Model 1 – Basit lineer regresyon: BMI ~ Weight
# ---------------------------------------------------------------------------
baslik("3. MODEL 1 – BASİT LİNEER REGRESYON (BMI ~ Weight)")
basit = LinearRegression()
basit.fit(X_train[["Weight"]], y_train)
y_pred_basit = basit.predict(X_test[["Weight"]])
print(f"Denklem: BMI = {basit.intercept_:.4f} + {basit.coef_[0]:.4f} × Weight")
m_basit = metrikler(y_test, y_pred_basit)
metrik_yazdir("Test", m_basit)

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X_test["Weight"], y_test, label="Test verisi", **NOKTA)
xs = np.linspace(X["Weight"].min(), X["Weight"].max(), 100).reshape(-1, 1)
ax.plot(xs, basit.predict(pd.DataFrame(xs, columns=["Weight"])), color=KIRMIZI,
        label=f"BMI = {basit.intercept_:.2f} + {basit.coef_[0]:.3f} × Weight")
ax.set_xlabel("Weight (kg)")
ax.set_ylabel("BMI")
ax.set_title(f"Model 1: Basit lineer regresyon  ·  Test R² = {m_basit['R2']:.3f}")
ax.legend(loc="upper left")
kaydet(fig, "02_basit_regresyon.png")

# ---------------------------------------------------------------------------
# 4. Model 2 – Çoklu lineer regresyon (sklearn)
# ---------------------------------------------------------------------------
baslik("4. MODEL 2 – ÇOKLU LİNEER REGRESYON (sklearn)")
coklu = LinearRegression()
coklu.fit(X_train, y_train)
y_pred_coklu = coklu.predict(X_test)

print(f"Kesişim (β0): {coklu.intercept_:.4f}")
katsayilar = pd.DataFrame({"Özellik": OZELLIKLER, "Katsayı (β)": coklu.coef_})

# Standartlaştırılmış katsayılar: hangi değişken daha etkili, karşılaştırılabilir olsun
scaler = StandardScaler().fit(X_train)
coklu_std = LinearRegression().fit(scaler.transform(X_train), y_train)
katsayilar["Standart β"] = coklu_std.coef_
print(katsayilar.round(4).to_string(index=False))

m_coklu_train = metrikler(y_train, coklu.predict(X_train))
m_coklu_test = metrikler(y_test, y_pred_coklu)
metrik_yazdir("Eğitim", m_coklu_train)
metrik_yazdir("Test", m_coklu_test)

# Düzeltilmiş R² (test seti üzerinde)
n, p = X_test.shape
adj_r2 = 1 - (1 - m_coklu_test["R2"]) * (n - 1) / (n - p - 1)
print(f"Düzeltilmiş R² (test): {adj_r2:.4f}")

# 5-katlı çapraz doğrulama
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_r2 = cross_val_score(LinearRegression(), X, y, cv=kf, scoring="r2")
print(f"5-katlı CV R²: {cv_r2.round(4)} → ortalama {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")

# Grafik: standartlaştırılmış katsayılar
std_sirali = katsayilar.assign(Etiket=["Age", "Gender (Male)", "Height", "Weight", "Aktivite"]) \
    .sort_values("Standart β")
fig, ax = plt.subplots(figsize=(8, 4))
renkler = [KIRMIZI if b > 0 else MAVI for b in std_sirali["Standart β"]]
cubuklar = ax.barh(std_sirali["Etiket"], std_sirali["Standart β"], color=renkler, height=0.6)
ax.axvline(0, color=REFERANS, linewidth=1)
for c, b in zip(cubuklar, std_sirali["Standart β"]):
    x = c.get_width()
    ax.text(x + (0.12 if x >= 0 else -0.12), c.get_y() + c.get_height() / 2, f"{b:+.3f}",
            va="center", ha="left" if x >= 0 else "right", fontsize=9, color=YAZI)
ax.set_xlim(-4.2, 6.6)
ax.set_xlabel("Standartlaştırılmış katsayı (1 std. sapma artışın BMI'ya etkisi)")
ax.set_title("Model 2: Değişkenlerin etkisi\nKırmızı BMI'yı artırır, mavi azaltır")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
kaydet(fig, "05_katsayilar.png")

# ---------------------------------------------------------------------------
# 5. Aynı modeli sıfırdan: Normal denklem  β = (XᵀX)⁻¹ Xᵀ y
# ---------------------------------------------------------------------------
baslik("5. NORMAL DENKLEM İLE SIFIRDAN ÇÖZÜM")
Xb = np.column_stack([np.ones(len(X_train)), X_train.to_numpy(dtype=float)])  # başa 1'ler sütunu (β0 için)
XtX = Xb.T @ Xb
Xty = Xb.T @ y_train.to_numpy()
beta = np.linalg.solve(XtX, Xty)  # inv(XtX) @ Xty ile aynı, sayısal olarak daha kararlı

print("β vektörü (normal denklem) ve sklearn karşılaştırması:")
sklearn_beta = np.r_[coklu.intercept_, coklu.coef_]
for ad, b_el, b_sk in zip(["β0 (kesişim)"] + OZELLIKLER, beta, sklearn_beta):
    print(f"  {ad:<24} {b_el:>12.6f}   sklearn: {b_sk:>12.6f}")
print(f"En büyük fark: {np.max(np.abs(beta - sklearn_beta)):.2e}")

Xb_test = np.column_stack([np.ones(len(X_test)), X_test.to_numpy(dtype=float)])
y_pred_elle = Xb_test @ beta
metrik_yazdir("Test (normal denklem)", metrikler(y_test, y_pred_elle))

# Örnek bir tahmini adım adım göster
ornek = X_test.iloc[0]
print("\nÖrnek tahmin (test setinin ilk satırı):")
toplam = beta[0]
satir = f"  BMI = {beta[0]:.4f}"
for ad, b in zip(OZELLIKLER, beta[1:]):
    satir += f" + ({b:.4f} × {ornek[ad]:.2f})"
    toplam += b * ornek[ad]
print(satir)
print(f"      = {toplam:.4f}   (gerçek BMI: {y_test.iloc[0]:.4f})")

# Grafik: gerçek vs tahmin + artıklar
artik = y_test - y_pred_coklu
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
gercek_tahmin_ciz(axes[0], y_test, y_pred_coklu, f"Gerçek vs tahmin  ·  Test R² = {m_coklu_test['R2']:.3f}")
axes[0].legend(loc="upper left")
axes[1].axhline(0, color=REFERANS, linestyle="--", linewidth=1.5)
axes[1].scatter(y_pred_coklu, artik, **NOKTA)
# Artıklardaki eğilimi göstermek için 2. derece eğri
katsayi = np.polyfit(y_pred_coklu, artik, 2)
xx = np.linspace(y_pred_coklu.min(), y_pred_coklu.max(), 200)
axes[1].plot(xx, np.polyval(katsayi, xx), color=KIRMIZI, label="Artık eğilimi (2. derece)")
axes[1].set_xlabel("Tahmin BMI")
axes[1].set_ylabel("Artık (gerçek − tahmin)")
axes[1].set_title("Artıklar: U şekli doğrusal olmayan ilişkiye işaret ediyor")
axes[1].legend(loc="upper center")
fig.suptitle("Model 2: Çoklu lineer regresyon", x=0.01, ha="left", fontsize=13, fontweight="bold", color=YAZI)
fig.tight_layout(rect=[0, 0, 1, 0.95])
kaydet(fig, "03_coklu_regresyon.png")

# ---------------------------------------------------------------------------
# 6. Model 3 – Log dönüşümlü regresyon
#    BMI = W / (H/100)²  →  log(BMI) = log(10000) + 1·log(W) − 2·log(H)
# ---------------------------------------------------------------------------
baslik("6. MODEL 3 – LOG DÖNÜŞÜMLÜ REGRESYON")
log_X_train = np.log(X_train[["Weight", "Height"]])
log_X_test = np.log(X_test[["Weight", "Height"]])
log_model = LinearRegression().fit(log_X_train, np.log(y_train))
y_pred_log = np.exp(log_model.predict(log_X_test))

print(
    f"Denklem: log(BMI) = {log_model.intercept_:.4f}"
    f" + {log_model.coef_[0]:.4f}·log(Weight)"
    f" + ({log_model.coef_[1]:.4f})·log(Height)"
)
print(f"Teorik:  log(BMI) = {np.log(10000):.4f} + 1.0000·log(Weight) + (-2.0000)·log(Height)")
m_log = metrikler(y_test, y_pred_log)
metrik_yazdir("Test", m_log)

# ---------------------------------------------------------------------------
# 7. Özet
# ---------------------------------------------------------------------------
baslik("7. ÖZET (test seti)")
ozet = pd.DataFrame(
    {
        "Model 1: BMI ~ Weight": m_basit,
        "Model 2: Çoklu regresyon": m_coklu_test,
        "Model 3: Log dönüşümlü": m_log,
    }
).T
print(ozet.round(4).to_string())

# Grafik: üç modelin gerçek vs tahmin karşılaştırması
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
for ax, (ad, tahmin, m) in zip(axes, [
    ("Model 1: BMI ~ Weight", y_pred_basit, m_basit),
    ("Model 2: Çoklu regresyon", y_pred_coklu, m_coklu_test),
    ("Model 3: Log dönüşümlü", y_pred_log, m_log),
]):
    gercek_tahmin_ciz(ax, y_test, tahmin, f"{ad}\nR² = {m['R2']:.4f}  ·  RMSE = {m['RMSE']:.3f}")
fig.suptitle("Üç modelin test seti tahminleri: noktalar çizgiye yaklaştıkça model iyileşiyor",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=YAZI)
fig.tight_layout(rect=[0, 0, 1, 0.94])
kaydet(fig, "06_model_karsilastirma.png")

# Grafik: metrikler (R² ve RMSE ayrı eksenlerde, farklı ölçekler)
model_adlari = ["Model 1\nBasit", "Model 2\nÇoklu", "Model 3\nLog"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, anahtar, baslik_metni, bicim in [
    (axes[0], "R2", "Test R² (yüksek daha iyi)", "{:.3f}"),
    (axes[1], "RMSE", "Test RMSE (düşük daha iyi, BMI birimi)", "{:.3f}"),
]:
    degerler = ozet[anahtar].to_numpy()
    cubuklar = ax.bar(model_adlari, degerler, color=MAVI, width=0.55)
    ust = max(degerler.max(), 1e-9)
    for c, d in zip(cubuklar, degerler):
        ax.text(c.get_x() + c.get_width() / 2, c.get_height() + ust * 0.02, bicim.format(d),
                ha="center", va="bottom", fontsize=10, color=YAZI)
    ax.set_ylim(0, ust * 1.18)
    ax.set_title(baslik_metni)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
fig.tight_layout()
kaydet(fig, "07_metrikler.png")

print(f"\nGrafikler kaydedildi: {CIKTI.relative_to(KLASOR)}/")
