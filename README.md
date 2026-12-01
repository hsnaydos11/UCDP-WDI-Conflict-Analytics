# 🌍 UCDP & World Bank (WDI) Global Conflict Analytics (1989–2025)

**End-to-End Cloud ELT Pipeline, Statistical Hypothesis Testing & Machine Learning Early-Warning System**  
*Uçtan Uca Bulut Veri Hattı (Fivetran → BigQuery → Looker Studio), Çıkarımsal İstatistik ve Makine Öğrenmesi Projesi*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Google BigQuery](https://img.shields.io/badge/Google%20BigQuery-Cloud%20DWH-4285F4?logo=googlebigquery&logoColor=white)](https://cloud.google.com/bigquery)
[![Fivetran](https://img.shields.io/badge/Fivetran-ELT%20Pipeline-0073FF)](https://www.fivetran.com/)
[![Looker Studio](https://img.shields.io/badge/Looker%20Studio-BI%20Dashboard-34A853?logo=looker&logoColor=white)](https://lookerstudio.google.com/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-ML%20Notebooks-F9AB00?logo=googlecolab&logoColor=black)](https://colab.research.google.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-DBSCAN%20%7C%20Classification-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

> **🇬🇧 Quick Summary:** An end-to-end data analytics and machine learning project analyzing **36 years of global armed conflict and macroeconomic data (1989–2025)** across **126 countries** and **418,000+ conflict events** using **UCDP v.26.1** and **World Bank WDI**. Automated ingestion via **Fivetran** into **Google BigQuery**, interactive multi-page dashboards in **Looker Studio**, statistical hypothesis validation (**ANOVA & t-test**), and **Python ML models (DBSCAN hotspot clustering & Logistic Regression early-warning system achieving ~18x risk lift)** in **Google Colab**.

---

## 📊 Temel Göstergeler (Key Dataset Metrics)

| Metrik / Gösterge | Değer | Kapsam / Kaynak |
| :--- | :--- | :--- |
| **İncelenen Dönem** | `1989 – 2025` (36 Yıl) | UCDP v.26.1 & Dünya Bankası (WDI) |
| **Toplam Çatışma Olayı** | `418.000+` | 126 Ülke, Küresel Ölçek |
| **Toplam Can Kaybı** | `4,3 Milyon` (`1,6 Mn` Sivil) | Devlet, Devlet Dışı ve Tek Taraflı Şiddet |
| **Küresel Silah İthalat Hacmi** | `$7,57 Trilyon` | Ülke-Yıl Panel Veri Analizi |
| **ML Erken Uyarı Performansı** | `~18x Risk Lift` | İlk %20 risk diliminde büyük olayların **%54'ünü** yakalama |

---

## 🏗️ Veri Mimarisi ve Teknoloji Yığını (Architecture & Tech Stack)

Proje, ham verinin bulut veri ambarına aktarılmasından iş zekâsı panellerine ve makine öğrenmesi modellerine kadar modern **ELT + Analitik** mimarisiyle kurgulanmıştır:

```mermaid
flowchart LR
    subgraph Sources["Veri Kaynakları"]
        A["UCDP v.26.1\n(418K+ Çatışma Olayı)"]
        B["World Bank WDI\n(Makroekonomik & Savunma Verileri)"]
    end

    subgraph CloudELT["Bulut Veri Hattı & DWH"]
        C["Fivetran\n(Otomatik ELT Veri Aktarımı)"]
        D["Google BigQuery\n(SQL Veri Modelleme & Panel Birleştirme)"]
    end

    subgraph AnalyticsML["İş Zekâsı & Makine Öğrenmesi"]
        E["Looker Studio (Data Studio)\n3 Sayfalı İnteraktif Karar Destek Paneli"]
        F["Google Colab (Python)\nANOVA / t-Testi · DBSCAN · Lojistik Regresyon"]
    end

    A --> C
    B --> C
    C --> D
    D --> E
    D --> F
```

- **Veri Entegrasyonu (ELT):** `Fivetran`
- **Bulut Veri Ambarı & Modelleme:** `Google BigQuery`, `SQL`
- **Veri Görselleştirme & BI:** `Looker Studio (Google Data Studio)`
- **İstatistik & Makine Öğrenmesi:** `Python` (`NumPy`, `Pandas`, `Scikit-learn`, `Matplotlib`, `Seaborn`), `Google Colab`
- **Proje Yönetimi:** `Agile / Trello` *(Hipotez doğrulama H1–H5, veri akışı ve 10/10 ML kontrol listesini kapsayan 27 tamamlanan iş paketi)*

---

## 🔍 Araştırma Soruları ve Analitik Bulgular

### 1. Silah İthalatı Çatışma Kayıplarını Artırıyor mu? *(Çıkarımsal İstatistik)*
- **Hipotez ($H_1$):** Ülkelerin silah ithalatındaki artıştan 1–3 yıl sonra muharebe ölüm sayıları ve çatışma olay sayıları arasında istatistiksel olarak anlamlı bir değişim vardır.
- **Test Sonuçları:**
  - `p_ANOVA = 0.0449 < 0.05`
  - `p_t-test = 0.00066 < 0.05`
  - `r = -0.0484` (zayıf negatif doğrusal korelasyon)
- **Sonuç:** Sıfır hipotezi ($H_0$) reddedilmiş; silah ithalat düzeyleri ile izleyen yıllardaki çatışma kayıpları arasında istatistiksel olarak anlamlı bir ilişki olduğu doğrulanmıştır.

### 2. Çatışma Ölümleri Nerede ve Ne Zaman Yoğunlaşıyor? *(1989–2025)*
- **Coğrafi Yoğunlaşma (Pareto Etkisi):** 126 ülkeden yalnızca **ilk 10 ülke** (*Ruanda, Etiyopya, Suriye, Ukrayna, Afganistan, Sudan, Kongo DC, Meksika, Irak, Nijerya*) toplam küresel ölümlerin **%73'ünü** oluşturmaktadır.
- **Yapısal Kırılmalar:** 1994 Ruanda soykırımı tek bir yılda ~772 bin kayıpla (%99,8 sivil) 36 yıllık tüm verinin **%18'ini** oluşturmaktadır. Bu bulgu, zaman serisi ortalamalarında uç değerlerin (outliers) ayrıca modellenmesi gerektiğini ortaya koymuştur.

### 3. Hangi Aktör Tipleri Sivilleri Daha Çok Hedefliyor? *(Toplam vs. Medyan Analizi)*
- **1.408 aktör-yıl** verisi incelendiğinde, yalnızca toplam sayılara bakmanın tekil uç olaylar (örn. 2025 SFA sıçraması) nedeniyle yanıltıcı olabileceği tespit edilmiştir.
- **Tipik Davranış (Medyan):** Sıradan bir aktör-yılda öldürülen sivil sayısının medyanı **devlet aktörlerinde 87**, **devlet dışı aktörlerde 61** olarak ölçülmüştür. Sivil koruma politikalarında aktör etiketinden ziyade **ani sıçrama yakalayan erken uyarı eşiklerinin** kullanılması önerilmiştir.

### 4. Son 10 Yılda Şiddetin Yapısal Dönüşümü *(2015–2025)*
- Toplam **216.383 olay** ve **1.791.676 can kaybı** (olay başına ortalama `8,28` ölüm; `%19,05` sivil kayıp payı).
- 2021–2022 zirvesi (Ukrayna ve Etiyopya savaşları) sonrasında çatışma olay sayısı artsa da olay başına ölüm yoğunluğu düşmüş; ancak 2025'te **tek taraflı şiddetin (one-sided violence)** keskin yükselişi sivil kayıp riskini yeniden artırmıştır.

---

## 🤖 Makine Öğrenmesi Modelleri ve Sonuçları (Google Colab)

### A) Mekânsal Sıcak Nokta Kümelemesi (`DBSCAN`)
- **Problem:** Ülke bazlı toplamlar, sınır aşan bölgesel çatışma koridorlarını gizlemektedir.
- **Çözüm:** Enlem-boylam koordinatları üzerinde `DBSCAN` yoğunluk tabanlı mekânsal kümeleme uygulanarak ülke sınırlarından bağımsız **en yüksek riskli 7 küresel sıcak nokta** tespit edilmiştir:
  1. **Suriye – Irak Hattı** (`DBSCAN #0`)
  2. **Afganistan** (`DBSCAN #71`)
  3. **Ukrayna** (`DBSCAN #114`)
  4. **Meksika** (`DBSCAN #41`)
  5. **Kongo DC** (`DBSCAN #3`)
  6. **Yemen** (`DBSCAN #4`)
  7. **Myanmar** (`DBSCAN #7`)

### B) Yüksek Ölümlü Olay (25+ Kayıp) Erken Uyarı Modeli (`Logistic Regression`)
- **Problem:** İnsani yardım ve gözlem kaynakları sınırlıyken, yeni başlayan bir çatışma olayının ağır kayıplı (`25+ ölüm`) bir krize dönüşme riskini **yalnızca olay anında bilinen değişkenlerle** önceden tahmin etmek.
- **Test Kümesi:** `2022 – 2025` dönemi, **104.000+ çatışma olayı**.
- **Model Çıktıları:**
  - **~18 Kat Risk Ayrımı (Lift):** Modelin *"Çok Yüksek Riskli (En üst %5)"* olarak işaretlediği olaylarda büyük olay gerçekleşme oranı **%11,0** iken, *"Çok Düşük Riskli"* grupta bu oran **%0,6**'da kalmıştır (tüm olayların baz ortalaması: `%2,9`).
  - **Operasyonel Kazanım (Gain Curve):** Rastgele tarama yerine modelin risk sıralamasına göre **yalnızca en riskli %20'lik olay dilimi incelendiğinde, tüm büyük çaplı olayların %54'ü** önceden yakalanabilmektedir.

---

## 🗂️ Proje Dosya Yapısı (Repository Structure)

```text
UCDP-WDI-Conflict-Analytics/
├── notebooks/               # Google Colab veri ön işleme, hipotez testleri ve ML (.ipynb)
├── sql/                     # Google BigQuery veri modelleme ve dönüşüm sorguları (.sql)
├── docs/
│   └── UCDP.pdf             # Proje yönetici sunumu ve Looker Studio dashboard çıktıları
└── README.md                # Proje dokümantasyonu ve metodoloji özeti
```

---

## 👥 Proje Ekibi ve İletişim

Bu çalışma **Çiğdem Durbal**, **Ata Laçin Tan**, **Furkan Yurtbak** ve **Hasan Aydos** tarafından uçtan uca veri analitiği ve makine öğrenmesi bitirme projesi olarak hazırlanmıştır.

- **Hasan Aydos** — *Computer Engineer | Data Scientist & AI Researcher*
- 🌐 **Portfolyo:** [hasanaydos.com.tr](https://hasanaydos.com.tr)
- 💼 **LinkedIn:** [linkedin.com/in/hasan-aydos-65306b257](https://www.linkedin.com/in/hasan-aydos-65306b257)
- 💻 **GitHub:** [github.com/hsnaydos11](https://github.com/hsnaydos11)
