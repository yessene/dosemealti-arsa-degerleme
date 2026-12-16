# Karar Destek için CBS ve Makine Öğrenmesi Tabanlı Arsa Değerleme Sistemi

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

**Ders:** BSM419 Coğrafi Bilgi Sistemleri, Bilgisayar Mühendisliği, Karabük Üniversitesi
*(ödev metninde bir yerde CME434 yazıyor; ders kodunu danışmanla teyit edin)*

**Grup üyeleri**

| Ad Soyad | Öğrenci No |
|---|---|
| Yassine EL HAMYDY | 2110205585 |
| Ayyoub ELFETOUAKI | 2210205553 |

**Danışman: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

**Canlı uygulama:** https://REPLACE-WITH-YOUR-APP.streamlit.app

> Sonuçlar yalnızca yol göstericidir; lisanslı bir değerleme uzmanının resmî ekspertizi değildir.

## Ne yapar?
Döşemealtı (Antalya) çevresindeki 300 satılık arsa ilanından arazi birim değerini (TL/m²) tahmin eder.
Uygulama: haritadan değer tahmini, “istenen fiyat makul mü?” kontrolü (±%15), bütçe/alan/imar araması, senaryolar (emsal, yeni durak, yeni park),
fiyat endeksi haritası (medyan = 100), CSV/GeoJSON yükleme, yeniden eğitme ve sonuçları indirme.
Uygulama çalışırken Google Earth Engine veya Google Maps çağırmaz; tüm katmanlar `backend/` klasöründedir.

## Sonuçlar (uzamsal blok çapraz doğrulama)
| Model | R² | RMSE (TL/m²) |
|---|---|---|
| Random Forest (seçilen) | 0.715 | 4284 |
| LightGBM | 0.706 | 4350 |
| XGBoost | 0.701 | 4383 |

Global Moran's I (TL/m²) = 0.70 (p = 0.001). Haritalar ve SHAP grafiği `docs/` içinde.

## Klasörler
- `app/` Streamlit uygulaması (`app.py`) ve arka uç mantığı (`core.py`)
- `backend/` modelin ve uygulamanın ihtiyaç duyduğu veri: öznitelik rasterı, OSM köşe noktaları, ızgara, model, herkese açık ilan verisi
- `pipeline/` veri hazırlama ve modelleme betikleri (GEE, OSM, Moran/LISA, eğitim, harita)
- `docs/` veri sözlüğü, haritalar, SHAP

## Çalıştırma
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Veri ve gizlilik
İlanlar herkese açık sitelerden **elle** toplanmıştır (bot/otomatik çekme yok). Satıcı adı ve telefon kaydedilmemiştir.
Bu depo ham ilan verisini, İlan No’yu veya URL’leri **içermez**; yalnızca modelin ihtiyaç duyduğu değişkenler
(koordinat, fiyat, m², imar, tarih ve öznitelikler) yayımlanmıştır. İlan No ve URL’ler özel rapor ekindedir.
Harita verisi © OpenStreetMap katkıda bulunanlar (ODbL).

## Boru hattını yeniden üretme
`pipeline/gee_features.js` (Earth Engine Code Editor) → `pipeline/osm_features.py` (Colab) → `pipeline/morans_lisa.py`
→ `pipeline/train_models.py` → `pipeline/make_value_map.py` → `pipeline/build_backend.py`. Özel girdi dosyaları (ilan numaralı veri) depoda yoktur.
