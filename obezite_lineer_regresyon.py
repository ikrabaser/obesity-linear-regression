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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

KLASOR = Path(__file__).resolve().parent
VERI = KLASOR / "obesity_data.csv"
CIKTI = KLASOR / "grafikler"
CIKTI.mkdir(exist_ok=True)

RANDOM_STATE = 42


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

# Korelasyon ısı haritası
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(korelasyon, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(korelasyon)), korelasyon.columns, rotation=45, ha="right")
ax.set_yticks(range(len(korelasyon)), korelasyon.columns)
for i in range(len(korelasyon)):
    for j in range(len(korelasyon)):
        deger = korelasyon.iloc[i, j]
        renk = "white" if abs(deger) > 0.6 else "black"  # koyu hücrede okunur olsun
        ax.text(j, i, f"{deger:.2f}", ha="center", va="center", fontsize=8, color=renk)
fig.colorbar(im, ax=ax)
ax.set_title("Korelasyon Matrisi")
fig.tight_layout()
fig.savefig(CIKTI / "01_korelasyon.png", dpi=120)
plt.close(fig)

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

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(X_test["Weight"], y_test, alpha=0.6, label="Gerçek")
xs = np.linspace(X["Weight"].min(), X["Weight"].max(), 100).reshape(-1, 1)
ax.plot(xs, basit.predict(pd.DataFrame(xs, columns=["Weight"])), color="red", label="Regresyon doğrusu")
ax.set_xlabel("Weight (kg)")
ax.set_ylabel("BMI")
ax.set_title(f"Basit Lineer Regresyon (R² = {m_basit['R2']:.3f})")
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "02_basit_regresyon.png", dpi=120)
plt.close(fig)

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

# Gerçek vs tahmin + artık grafikleri
artik = y_test - y_pred_coklu
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y_test, y_pred_coklu, alpha=0.6)
lim = [y.min() - 1, y.max() + 1]
axes[0].plot(lim, lim, "r--", label="y = x")
axes[0].set_xlabel("Gerçek BMI")
axes[0].set_ylabel("Tahmin BMI")
axes[0].set_title(f"Çoklu Regresyon – Gerçek vs Tahmin (R² = {m_coklu_test['R2']:.3f})")
axes[0].legend()
axes[1].scatter(y_pred_coklu, artik, alpha=0.6)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set_xlabel("Tahmin BMI")
axes[1].set_ylabel("Artık (gerçek − tahmin)")
axes[1].set_title("Artık Grafiği")
fig.tight_layout()
fig.savefig(CIKTI / "03_coklu_regresyon.png", dpi=120)
plt.close(fig)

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
metrik_yazdir("Test", metrikler(y_test, y_pred_log))

# ---------------------------------------------------------------------------
# 7. Özet
# ---------------------------------------------------------------------------
baslik("7. ÖZET (test seti)")
ozet = pd.DataFrame(
    {
        "Model 1: BMI ~ Weight": m_basit,
        "Model 2: Çoklu regresyon": m_coklu_test,
        "Model 3: Log dönüşümlü": metrikler(y_test, y_pred_log),
    }
).T
print(ozet.round(4).to_string())
print(f"\nGrafikler kaydedildi: {CIKTI.relative_to(KLASOR)}/")
