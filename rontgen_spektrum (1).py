"""
Röntgen Tüpü Spektrum Simülatörü
Kramers yasası (sürekli spektrum) + K_alpha karakteristik çizgisi
Kütüphaneler: numpy, scipy, pandas, matplotlib
"""
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import constants

# 1) HEDEF MADDE VERİLERİ
HEDEFLER = {
    "Tungsten": {"Z": 74, "k_esik_kev": 69.525, "k_alpha_kev": 59.318},
    "Bakır":    {"Z": 29, "k_esik_kev": 8.979,  "k_alpha_kev": 8.048},
}

# 2) KARŞILAŞTIRILACAK SENARYOLAR (istediğin gibi değiştir)
SENARYOLAR = [
    {"hedef": "Tungsten", "V_kv": 50.0, "I_ma": 10.0},
    {"hedef": "Tungsten", "V_kv": 85.0, "I_ma": 10.0},
    {"hedef": "Bakır",    "V_kv": 20.0, "I_ma": 10.0},
    {"hedef": "Bakır",    "V_kv": 20.0, "I_ma": 20.0},
]

# 3) YARDIMCI FONKSİYONLAR
def kev_to_pm(enerji_kev):
    """Foton enerjisini (keV) dalga boyuna (pm) çevirir: lambda = hc / E."""
    enerji_j = enerji_kev * 1000.0 * constants.e
    return (constants.h * constants.c) / enerji_j * 1e12


def kramers_spektrumu(lam_pm, lam_min_pm, Z, akim_ma):
    """Sürekli spektrum: I(l) ~ Z * I * (l / l_min - 1) / l^2  (l >= l_min)."""
    siddet = np.zeros_like(lam_pm)
    bolge = lam_pm >= lam_min_pm
    siddet[bolge] = (
        Z * akim_ma * (lam_pm[bolge] / lam_min_pm - 1.0) / lam_pm[bolge] ** 2
    ) * 1e4
    return siddet


def gauss_pik(lam_pm, merkez_pm, genlik, sigma_pm=0.8):
    """K_alpha çizgisini grafikte görünür kılmak için dar bir Gauss piki."""
    return genlik * np.exp(-0.5 * ((lam_pm - merkez_pm) / sigma_pm) ** 2)


# 4) TEK BİR SENARYONUN ANALİZİ
def senaryo_analiz(senaryo, lam_pm):
    hedef = HEDEFLER[senaryo["hedef"]]
    V, I, Z = senaryo["V_kv"], senaryo["I_ma"], hedef["Z"]

    lam_min = kev_to_pm(V)                      # lambda_min = hc / eV
    lam_ka = kev_to_pm(hedef["k_alpha_kev"])    # K_alpha dalga boyu
    ka_aktif = V > hedef["k_esik_kev"]          # eşik kontrolü

    spektrum = kramers_spektrumu(lam_pm, lam_min, Z, I)

    ka_siddet = 0.0
    if ka_aktif:
        asiri = (V - hedef["k_esik_kev"]) / hedef["k_esik_kev"]
        taban = kramers_spektrumu(np.array([lam_ka]), lam_min, Z, I)[0]
        ka_siddet = taban * (3.0 + 10.0 * math.log1p(asiri))
        spektrum = spektrum + gauss_pik(lam_pm, lam_ka, ka_siddet)

    # Toplam bağıl şiddet: eğrinin altındaki alan (yamuk kuralı)
    toplam = np.trapz(spektrum, lam_pm) if hasattr(np, "trapz") else np.trapezoid(spektrum, lam_pm)

    kayit = {
        "Hedef": senaryo["hedef"],
        "V (kV)": V,
        "I (mA)": I,
        "λ_min (pm)": round(lam_min, 2),
        "K_α": "Aktif" if ka_aktif else "Yok",
        "λ(K_α) (pm)": round(lam_ka, 2) if ka_aktif else "-",
        "Toplam Şiddet (bağıl)": round(toplam, 2),
    }
    return kayit, spektrum, lam_min, lam_ka, ka_aktif


# 5) ANA PROGRAM
def main():
    lam_pm = np.linspace(5, 220, 4000)
    kayitlar, sonuclar = [], []

    for sen in SENARYOLAR:
        kayit, spektrum, lam_min, lam_ka, ka_aktif = senaryo_analiz(sen, lam_pm)
        kayitlar.append(kayit)
        sonuclar.append((sen, spektrum, lam_min, lam_ka, ka_aktif))

    df = pd.DataFrame(kayitlar)
    df.index = df.index + 1
    df.index.name = "Senaryo"
    print("=== RÖNTGEN TÜPÜ SPEKTRUM TABLOSU ===")
    print(df.to_string())
    df.to_csv("spektrum_sonuclari.csv", encoding="utf-8-sig")

    # Grafik: her senaryo için ayrı alt grafik
    n = len(sonuclar)
    sutun = 2
    satir = math.ceil(n / sutun)
    fig, eksenler = plt.subplots(satir, sutun, figsize=(11, 4 * satir))
    eksenler = np.array(eksenler).reshape(-1)

    for ax, (sen, spektrum, lam_min, lam_ka, ka_aktif) in zip(eksenler, sonuclar):
        ax.plot(lam_pm, spektrum, color="tab:blue")
        ax.axvline(lam_min, color="tab:red", linestyle="--",
                   label=f"λ_min = {lam_min:.1f} pm")
        if ka_aktif:
            ax.axvline(lam_ka, color="tab:green", linestyle=":",
                       label=f"K_α = {lam_ka:.1f} pm")
        ax.set_title(f"{sen['hedef']} | {sen['V_kv']} kV | {sen['I_ma']} mA")
        ax.set_xlabel("Dalga boyu (pm)")
        ax.set_ylabel("Bağıl şiddet")
        ax.legend()
        ax.grid(alpha=0.3)

    for ax in eksenler[n:]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig("rontgen_spektrum.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
