import io, json, datetime as dt, joblib
import numpy as np, pandas as pd, streamlit as st, folium, branca.colormap as bcm
from matplotlib import colormaps
from streamlit_folium import st_folium
import core

TITLE = 'Karar Destek için CBS ve Makine Öğrenmesi Tabanlı Arsa Değerleme Sistemi'
COURSE = 'BSM419 Coğrafi Bilgi Sistemleri, Bilgisayar Mühendisliği, Karabük Üniversitesi'
STUDENTS = ['Yassine EL HAMYDY (2110205585)', 'Ayyoub ELFETOUAKI (2210205553)']
ADVISOR = 'Danışman: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab'
DISCLAIMER = 'Sonuçlar yalnızca yol göstericidir ve lisanslı bir değerleme uzmanının resmî ekspertizi değildir.'
COLORS = {'Ucuz': '#2e9e4f', 'Makul': '#2b7bba', 'Pahalı': '#d7301f'}

st.set_page_config(page_title='Arsa Değerleme – Döşemealtı', page_icon='🗺️', layout='wide')

# ---------------- state ----------------
@st.cache_resource
def backend(): return core.load_backend()
B = backend()

def init():
    if 'bundle' in st.session_state: return
    data = B['listings'].copy()
    try: model = joblib.load(core.BACK / 'model.joblib')
    except Exception: model = core.train(data, 'v1.0', '')[0]
    st.session_state.bundle = dict(model=model, data=data, meta=B['meta'], history=[B['meta']])
    st.session_state.update(m2=500.0, imar='Konut', tapu='Müstakil Tapulu', kaks=0.6, kaks_unk=False, gabari=0.0,
                            sel=(float(B['grid']['lat'].mean()), float(B['grid']['lon'].mean())), last_click='', pick='—', scn_pt=None)
init()
BUN = st.session_state.bundle; MODEL, DATA, META = BUN['model'], BUN['data'], BUN['meta']
DEF_KAKS = {'Konut': .6, 'Villa': .6, 'Tarla': 0., 'Ticari': .5, 'Sanayi': .45, 'Karma': .4, 'Bağ-Bahçe': 0.}

def on_imar(): st.session_state.kaks = DEF_KAKS.get(st.session_state.imar, .6)
def on_pick():
    p = st.session_state.pick
    if p == '—': return
    r = DATA[DATA.id == p].iloc[0]
    st.session_state.update(sel=(float(r.latitude), float(r.longitude)), m2=float(r.m2), imar=r.imar_durumu, tapu=r.tapu_durumu,
                            kaks=0.0 if pd.isna(r.kaks) else float(r.kaks), kaks_unk=bool(pd.isna(r.kaks)),
                            gabari=0.0 if pd.isna(r.gabari) else float(r.gabari))

# ---------------- header (every view) ----------------
st.title(TITLE)
st.markdown(f'**{COURSE}**  \n' + ' · '.join(STUDENTS) + f'  \n**{ADVISOR}**')
st.warning(DISCLAIMER, icon='⚠️')

# ---------------- sidebar: parcel + location ----------------
sb = st.sidebar
sb.header('Parsel bilgileri')
sb.number_input('Alan (m²)', 20.0, 500000.0, step=10.0, key='m2')
sb.selectbox('İmar durumu', core.IMAR, key='imar', on_change=on_imar)
sb.selectbox('Tapu durumu', core.TAPU, key='tapu')
sb.checkbox('KAKS (emsal) belirtilmemiş', key='kaks_unk')
sb.number_input('KAKS (emsal)', 0.0, 3.0, step=0.05, key='kaks', disabled=st.session_state.kaks_unk)
sb.number_input('Gabari (m, 0 = belirtilmemiş)', 0.0, 60.0, step=0.5, key='gabari')
sb.selectbox('Veri setinden ilan seç (isteğe bağlı)', ['—'] + list(DATA.id), key='pick', on_change=on_pick)
with sb.expander('Koordinatı elle gir'):
    c = st.text_input('enlem, boylam', placeholder='37.0123, 30.6123')
    if st.button('Uygula') and c:
        try: la, lo = [float(v) for v in c.replace(';', ',').split(',')]; st.session_state.sel = (la, lo)
        except ValueError: st.error('Biçim: 37.0123, 30.6123')
coord_ph = sb.empty()
sb.caption(f'Model {META["version"]} · {META["date"]}')

def parcel():
    s = st.session_state
    return dict(m2=s.m2, imar=s.imar, kaks=np.nan if s.kaks_unk else s.kaks, gabari=s.gabari, tapu=s.tapu)

def value_at(lat, lon, price=None, extra=None, **over):
    F = core.location_features(B, lon, lat, extra); p = parcel() | over
    if F[core.BANDS].isna().any(axis=None): return None
    X = core.design(F, p['m2'], p['imar'], p['kaks'], p['gabari'], p['tapu'])
    return float(core.predict(MODEL, X)[0])

def base_map(center=None, zoom=11):
    m = folium.Map(location=center or [B['grid']['lat'].mean(), B['grid']['lon'].mean()], zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer('OpenStreetMap', name='Altlık harita (isteğe bağlı)', show=True).add_to(m)
    return m

def legend(vmin, vmax, cmap, caption):
    cm = colormaps[cmap]; return bcm.LinearColormap([cm(i / 6) for i in range(7)], vmin=vmin, vmax=vmax, caption=caption)

def classes(df):
    lab = [core.label(a, p)[0] for a, p in zip(df.unit_tl_m2, df.pred_oof)]
    return df.assign(sinif=lab, fark=(df.unit_tl_m2 / df.pred_oof - 1).round(3))

@st.cache_data(show_spinner='Değer yüzeyi hesaplanıyor…')
def surface(_model, version, m2, imar, kaks, gabari, tapu):
    v = core.grid_predict(B, _model, m2, imar, kaks, gabari, tapu); return v, float(np.median(v))

def add_listings(m, df):
    for r in df.itertuples():
        folium.CircleMarker([r.latitude, r.longitude], radius=5, color='#222', weight=.6, fill=True, fill_color=COLORS[r.sinif], fill_opacity=.9,
            tooltip=f'{r.id} · {r.imar_durumu} · {r.m2:,.0f} m² · {r.fiyat_tl:,.0f} TL · {r.unit_tl_m2:,.0f} TL/m² (tahmin {r.pred_oof:,.0f}) · {r.sinif}').add_to(m)

def mark_sel(m):
    folium.Marker(st.session_state.sel, icon=folium.Icon(color='black', icon='star'), tooltip='Seçili konum').add_to(m)

tabs = st.tabs(['🗺️ Harita ve Değer', '✅ Makul Fiyat', '🔎 Arsa Ara', '🧪 Senaryo', '📈 Fiyat Endeksi', '⬆️ Veri Yükle ve Güncelle', 'ℹ️ Yöntem'])

# ---------------- 1. map + value ----------------
with tabs[0]:
    st.caption('Haritada herhangi bir yere tıklayın: seçilen konum için sol taraftaki parsel bilgileriyle tahmin hesaplanır. Noktalar ilanlardır (renk: tahmine göre ucuz / makul / pahalı).')
    c1, c2, c3 = st.columns([2, 2, 2])
    overlay = c1.radio('Katman', ['Yok', 'Tahmini TL/m² (sol taraftaki parsel)', 'Fiyat endeksi'], horizontal=True)
    f_imar = c2.multiselect('İmar filtresi', core.IMAR, default=core.IMAR)
    f_cls = c3.multiselect('Değer sınıfı', list(COLORS), default=list(COLORS))
    L = classes(DATA); L = L[L.imar_durumu.isin(f_imar) & L.sinif.isin(f_cls)]
    m = base_map(st.session_state.sel, 11)
    p = parcel()
    if overlay != 'Yok':
        v, med = surface(MODEL, META['version'], p['m2'], p['imar'], p['kaks'], p['gabari'], p['tapu'])
        if overlay.startswith('Fiyat'):
            img = core.to_image(B, v / med * 100, 40, 200, colormaps['RdYlBu_r']); lg = legend(40, 200, 'RdYlBu_r', 'Fiyat endeksi (çalışma alanı medyanı = 100)')
        else:
            img = core.to_image(B, v, np.percentile(v, 2), np.percentile(v, 98), colormaps['YlOrRd']); lg = legend(np.percentile(v, 2), np.percentile(v, 98), 'YlOrRd', 'Tahmini değer (TL/m²)')
        folium.raster_layers.ImageOverlay(img, core.grid_bounds_ll(B), opacity=.7, name='Değer yüzeyi').add_to(m); lg.add_to(m)
    add_listings(m, L); mark_sel(m); folium.LayerControl().add_to(m)
    out = st_folium(m, height=560, use_container_width=True, returned_objects=['last_clicked'], key='map1')
    ck = out.get('last_clicked') if out else None
    if ck and json.dumps(ck) != st.session_state.last_click:
        st.session_state.last_click = json.dumps(ck); st.session_state.sel = (ck['lat'], ck['lng']); st.rerun()
    lat, lon = st.session_state.sel
    pv = value_at(lat, lon)
    if pv is None: st.error('Seçilen konum çalışma alanının (Döşemealtı çevresi) dışında.')
    else:
        _, med = surface(MODEL, META['version'], p['m2'], p['imar'], p['kaks'], p['gabari'], p['tapu'])
        a, b, c = st.columns(3)
        a.metric('Tahmini birim değer', f'{pv:,.0f} TL/m²'); b.metric('Parsel toplam değeri', f'{pv * p["m2"]:,.0f} TL')
        c.metric('Fiyat endeksi (medyan = 100)', f'{pv / med * 100:.0f}')
        st.caption(f'Tipik hata yaklaşık ±%20 (uzamsal çapraz doğrulama). Konum: {lat:.5f}, {lon:.5f}')
        res = pd.DataFrame([dict(enlem=lat, boylam=lon, **p, tahmin_tl_m2=round(pv), tahmin_toplam_tl=round(pv * p['m2']), endeks=round(pv / med * 100), model=META['version'])])
        st.download_button('Sonucu indir (CSV)', res.to_csv(index=False).encode('utf-8-sig'), 'degerleme_sonucu.csv', 'text/csv')

# ---------------- 2. fair price ----------------
with tabs[1]:
    st.subheader('İstenen fiyat makul mü?')
    st.caption('Konumu haritadan, koordinattan veya veri setinden seçin; parsel bilgileri sol tarafta. Ölçüt: tahminin ±%15 aralığı = makul.')
    lat, lon = st.session_state.sel
    default_price = float(DATA[DATA.id == st.session_state.pick].fiyat_tl.iloc[0]) if st.session_state.pick != '—' else 8_000_000.0
    ask = st.number_input('İstenen toplam fiyat (TL)', 10_000.0, 5e9, default_price, step=50_000.0, key=f'ask_{st.session_state.pick}')
    pv = value_at(lat, lon)
    if pv is None: st.error('Seçilen konum çalışma alanı dışında.')
    else:
        asking_u = ask / parcel()['m2']; lab, r = core.label(asking_u, pv)
        a, b, c = st.columns(3)
        a.metric('İstenen', f'{asking_u:,.0f} TL/m²'); b.metric('Tahmin', f'{pv:,.0f} TL/m²'); c.metric('Fark', f'%{r * 100:+.0f}')
        st.markdown(f'### Sonuç: <span style="color:{COLORS[lab]}">{lab.upper()}</span>', unsafe_allow_html=True)
        st.write(f'Makul aralık: **{pv * (1 - core.TOL) * parcel()["m2"]:,.0f} – {pv * (1 + core.TOL) * parcel()["m2"]:,.0f} TL** (toplam).')
        st.caption('Model ilan (istenen) fiyatlarıyla eğitildi, gerçekleşen satış fiyatlarıyla değil; pazarlık payı yansımaz.')

# ---------------- 3. search ----------------
with tabs[2]:
    st.subheader('Bütçeye ve imara göre arsa ara')
    a, b, c = st.columns(3)
    budget = a.number_input('En çok bütçe (TL)', 100_000.0, 5e9, 10_000_000.0, step=250_000.0)
    amin, amax = b.slider('Alan (m²)', 20, int(DATA.m2.max()), (300, 1000))
    imar_s = c.multiselect('İmar', core.IMAR, default=['Konut', 'Villa'], key='imar_search')
    S = classes(DATA); S = S[(S.fiyat_tl <= budget) & S.m2.between(amin, amax) & S.imar_durumu.isin(imar_s)].sort_values('fark')
    st.write(f'**{len(S)}** ilan bulundu. Sıralama: istenen fiyatın tahminden ne kadar düşük olduğuna göre (en uygun değer üstte).')
    m = base_map(None, 11)
    for i, r in enumerate(S.itertuples()):
        top = i < 10
        folium.CircleMarker([r.latitude, r.longitude], radius=8 if top else 4, color='#222', weight=.6, fill=True, fill_color='#2e9e4f' if top else '#999', fill_opacity=.9,
            tooltip=f'{"#" + str(i + 1) if top else ""} {r.id} · {r.m2:,.0f} m² · {r.fiyat_tl:,.0f} TL · fark %{r.fark * 100:+.0f}').add_to(m)
    folium.LayerControl().add_to(m); st_folium(m, height=460, use_container_width=True, returned_objects=[], key='map3')
    show = S[['id', 'imar_durumu', 'm2', 'fiyat_tl', 'unit_tl_m2', 'pred_oof', 'fark', 'sinif', 'latitude', 'longitude']].rename(columns={'unit_tl_m2': 'istenen_tl_m2', 'pred_oof': 'tahmin_tl_m2'})
    st.dataframe(show.head(25), width='stretch', hide_index=True)
    st.download_button('Listeyi indir (CSV)', show.to_csv(index=False).encode('utf-8-sig'), 'arama_sonucu.csv', 'text/csv')

# ---------------- 4. scenario ----------------
with tabs[3]:
    st.subheader('Senaryo analizi')
    st.caption('Seçili parsel için emsali değiştirin veya yeni bir durak/metro ya da park ekleyip tahmindeki değişimi görün. Yeni nesne için haritaya tıklayın.')
    lat, lon = st.session_state.sel; p = parcel()
    kind = st.radio('Senaryo', ['Emsal (KAKS) değişimi', 'Yeni toplu taşıma / metro durağı', 'Yeni park'], horizontal=True)
    new_k = st.slider('Yeni KAKS', 0.0, 2.0, 1.0, 0.05) if kind.startswith('Emsal') else None
    m = base_map(st.session_state.sel, 12); mark_sel(m)
    if st.session_state.scn_pt: folium.Marker(st.session_state.scn_pt, icon=folium.Icon(color='green', icon='plus'), tooltip='Yeni nesne').add_to(m)
    delta_layer = None
    if new_k is None:
        st.info('Yeni nesnenin yerini haritada tıklayarak seçin.')
    base_v = value_at(lat, lon)
    if base_v is None: st.error('Seçili konum çalışma alanı dışında.')
    elif new_k is not None:
        nv = value_at(lat, lon, kaks=new_k)
        a, b, c = st.columns(3); a.metric('Önce', f'{base_v:,.0f} TL/m²'); b.metric('Sonra', f'{nv:,.0f} TL/m²', f'{(nv / base_v - 1) * 100:+.1f}%'); c.metric('Parsel değeri farkı', f'{(nv - base_v) * p["m2"]:+,.0f} TL')
    elif st.session_state.scn_pt:
        la, lo = st.session_state.scn_pt; ux, uy = core.TO_UTM.transform(lo, la); layer = 'bus_stop' if 'toplu' in kind else 'park'
        nv = value_at(lat, lon, extra={layer: [(ux, uy)]})
        a, b, c = st.columns(3); a.metric('Önce', f'{base_v:,.0f} TL/m²'); b.metric('Sonra', f'{nv:,.0f} TL/m²', f'{(nv / base_v - 1) * 100:+.1f}%'); c.metric('Parsel değeri farkı', f'{(nv - base_v) * p["m2"]:+,.0f} TL')
        g = B['grid']; near = np.hypot(g['x'] - ux, g['y'] - uy) < 5000; dist = {}
        for k in core.DIST: dist[k] = g[k]
        d_new = np.hypot(g['x'] - ux, g['y'] - uy); dist[f'dist_{layer}_m'] = np.minimum(g[f'dist_{layer}_m'], d_new)
        before, _ = surface(MODEL, META['version'], p['m2'], p['imar'], p['kaks'], p['gabari'], p['tapu'])
        after = core.grid_predict(B, MODEL, p['m2'], p['imar'], p['kaks'], p['gabari'], p['tapu'], dist)
        ch = np.where(near, (after / before - 1) * 100, np.nan)
        folium.raster_layers.ImageOverlay(core.to_image(B, ch, -10, 10, colormaps['PiYG']), core.grid_bounds_ll(B), opacity=.75, name='Değişim (%)').add_to(m)
        legend(-10, 10, 'PiYG', 'Tahmini değerdeki değişim (%), 5 km yarıçap').add_to(m)
        st.caption(f'Harita: yeni nesnenin 5 km çevresinde, sol taraftaki parsel tipi için değer değişimi. En büyük artış %{np.nanmax(ch):+.1f}.')
    out = st_folium(m, height=500, use_container_width=True, returned_objects=['last_clicked'], key='map4')
    ck = out.get('last_clicked') if out else None
    if ck and new_k is None and (ck['lat'], ck['lng']) != st.session_state.scn_pt:
        st.session_state.scn_pt = (ck['lat'], ck['lng']); st.rerun()

# ---------------- 5. index ----------------
with tabs[4]:
    st.subheader('Arsa fiyat endeksi (çalışma alanı medyanı = 100)')
    p = parcel(); v, med = surface(MODEL, META['version'], p['m2'], p['imar'], p['kaks'], p['gabari'], p['tapu'])
    st.caption(f'Referans parsel: {p["imar"]}, {p["m2"]:,.0f} m². Medyan değer: {med:,.0f} TL/m². Endeks 100 = çalışma alanındaki hücrelerin medyanı; 150 = medyanın 1,5 katı.')
    m = base_map(None, 10)
    folium.raster_layers.ImageOverlay(core.to_image(B, v / med * 100, 40, 200, colormaps['RdYlBu_r']), core.grid_bounds_ll(B), opacity=.8).add_to(m)
    legend(40, 200, 'RdYlBu_r', 'Fiyat endeksi (çalışma alanı medyanı = 100)').add_to(m)
    st_folium(m, height=560, use_container_width=True, returned_objects=[], key='map5')
    q = np.percentile(v, [5, 25, 50, 75, 95]); st.write('Yüzdelikler (TL/m²): ' + ' · '.join(f'%{k}: {x:,.0f}' for k, x in zip([5, 25, 50, 75, 95], q)))
    g = B['grid']; tab = pd.DataFrame(dict(enlem=g['lat'].round(5), boylam=g['lon'].round(5), tahmin_tl_m2=v.round(0), endeks=(v / med * 100).round(1)))
    st.download_button(f'Izgara değerlerini indir (CSV, {len(tab):,} hücre)', tab.to_csv(index=False).encode(), 'arazi_degeri_izgara.csv', 'text/csv')

# ---------------- 6. upload + retrain ----------------
def read_upload(f):
    if f.name.lower().endswith(('.geojson', '.json')):
        j = json.load(f); rows = []
        for ft in j.get('features', []):
            g = ft.get('geometry') or {}
            if g.get('type') != 'Point': raise ValueError('GeoJSON yalnızca Point geometrileri içermelidir.')
            rows.append(dict(ft.get('properties') or {}, longitude=g['coordinates'][0], latitude=g['coordinates'][1]))
        return pd.DataFrame(rows)
    return pd.read_csv(f)

def validate(df):
    err, req = [], ['latitude', 'longitude', 'm2', 'fiyat_tl', 'imar_durumu', 'tapu_durumu']
    miss = [c for c in req if c not in df.columns]
    if miss: return None, [f'Eksik sütun(lar): {", ".join(miss)}. Şablondaki sütunları kullanın.']
    df = df.copy()
    for c in ['latitude', 'longitude', 'm2', 'fiyat_tl', 'kaks', 'gabari']:
        if c not in df.columns: df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors='coerce') if c in req + ['kaks', 'gabari'] else df[c]
    for c in req[:4]:
        for i in df.index[df[c].isna()]: err.append(f'Satır {i + 2}: "{c}" boş veya sayı değil.')
    ok = df[req[:4]].notna().all(axis=1)
    for i in df.index[ok & ((df.m2 <= 0) | (df.m2 > 1e6))]: err.append(f'Satır {i + 2}: m² 0 ile 1.000.000 arasında olmalı.')
    for i in df.index[ok & (df.fiyat_tl <= 0)]: err.append(f'Satır {i + 2}: fiyat sıfırdan büyük olmalı.')
    for i in df.index[~df.imar_durumu.isin(core.IMAR)]: err.append(f'Satır {i + 2}: imar_durumu "{df.imar_durumu[i]}" geçersiz. Geçerli: {", ".join(core.IMAR)}.')
    for i in df.index[~df.tapu_durumu.isin(core.TAPU)]: err.append(f'Satır {i + 2}: tapu_durumu "{df.tapu_durumu[i]}" geçersiz. Geçerli: {", ".join(core.TAPU)}.')
    for i in df.index[ok & ~(df.latitude.between(-90, 90) & df.longitude.between(-180, 180))]: err.append(f'Satır {i + 2}: koordinat geçersiz (enlem −90..90, boylam −180..180; WGS84 ondalık derece).')
    if err: return None, err
    F = core.location_features(B, df.longitude.values, df.latitude.values); F.index = df.index
    for i in df.index[F[core.BANDS].isna().any(axis=1)]: err.append(f'Satır {i + 2}: konum çalışma alanının dışında (Döşemealtı çevresi).')
    if err: return None, err
    for c in core.BANDS + core.DIST:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors='coerce'); F[c] = v.where(v.notna(), F[c])
    out = df.assign(**{c: F[c] for c in core.BANDS + core.DIST}, x=F.x, y=F.y)
    out['unit_tl_m2'] = out.fiyat_tl / out.m2
    out['date'] = pd.to_datetime(out.get('ilan_tarihi', pd.Series(dt.date.today(), index=out.index)), errors='coerce').fillna(pd.Timestamp.today()).dt.strftime('%Y-%m-%d')
    return out, []

with tabs[5]:
    st.subheader('Yeni veri yükle ve modeli güncelle')
    tmpl = pd.DataFrame([dict(ilan_tarihi='2026-12-10', latitude=37.0123, longitude=30.6123, m2=500, fiyat_tl=6000000, imar_durumu='Konut', tapu_durumu='Müstakil Tapulu', kaks=0.6, gabari='')])
    st.download_button('Şablonu indir (CSV)', tmpl.to_csv(index=False).encode(), 'sablon.csv', 'text/csv')
    st.caption('Zorunlu sütunlar: latitude, longitude (WGS84), m2, fiyat_tl, imar_durumu, tapu_durumu. İsteğe bağlı: ilan_tarihi, kaks, gabari ve öznitelik sütunları (ndvi, dist_road_m, …; boşsa sistem yerel katmanlardan hesaplar). GeoJSON için Point geometrisi ve aynı özellikler.')
    up = st.file_uploader('CSV veya GeoJSON', type=['csv', 'geojson', 'json'])
    if up:
        try: new, errs = validate(read_upload(up))
        except Exception as e: new, errs = None, [f'Dosya okunamadı: {e}']
        if errs:
            st.error(f'{len(errs)} hata bulundu, yükleme yapılmadı:'); st.code('\n'.join(errs[:25]) + (f'\n… ve {len(errs) - 25} hata daha' if len(errs) > 25 else ''))
        else:
            st.success(f'{len(new)} ilan doğrulandı.'); st.dataframe(new[['date', 'imar_durumu', 'm2', 'fiyat_tl', 'unit_tl_m2', 'latitude', 'longitude']].head(10), hide_index=True)
            if st.button('Yeniden eğit ve sonuçları güncelle', type='primary'):
                with st.spinner('Model yeniden eğitiliyor (uzamsal çapraz doğrulama dahil)…'):
                    new = new.assign(id=[f'U{len(DATA) + i + 1:03d}' for i in range(len(new))])
                    keep = [c for c in DATA.columns if c != 'pred_oof']
                    D2 = pd.concat([DATA[keep], new.reindex(columns=keep)], ignore_index=True).drop_duplicates(['latitude', 'longitude', 'fiyat_tl'])
                    ver = f'v1.{len(BUN["history"])}'
                    model2, D2, meta2 = core.train(D2, ver, f'+{len(new)} yüklenen ilan')
                    BUN.update(model=model2, data=D2, meta=meta2); BUN['history'].append(meta2)
                st.rerun()
    h = BUN['history']
    if len(h) > 1:
        a, b = h[-2], h[-1]; st.markdown(f'#### Güncelleme sonucu: {a["version"]} → {b["version"]} ({b["date"]})')
        st.table(pd.DataFrame({'Önce': [a['metrics'][k] for k in ['R2', 'RMSE', 'within15', 'n']], 'Sonra': [b['metrics'][k] for k in ['R2', 'RMSE', 'within15', 'n']]},
                              index=['R² (uzamsal CV)', 'RMSE (TL/m²)', '±%15 içinde (%)', 'İlan sayısı']).round(3))
        st.caption('Haritalar, fiyat endeksi ve aramalar yeni modelle güncellendi.')
    st.write(f'Aktif model: **{META["version"]}**, {META["date"]}, {META["n_train"]} ilan.')
    buf = io.BytesIO(); joblib.dump(MODEL, buf)
    c1, c2, c3 = st.columns(3)
    c1.download_button('Güncel veri seti (CSV)', DATA.to_csv(index=False).encode(), f'veri_{META["version"]}.csv', 'text/csv')
    c2.download_button('Güncel model (joblib)', buf.getvalue(), f'model_{META["version"]}.joblib')
    if c3.button('Başlangıç modeline dön'):
        for k in ['bundle']: st.session_state.pop(k, None)
        st.rerun()
    st.caption('Not: Barındırma ortamı geçicidir; güncellenen model oturum boyunca saklanır, kalıcı olması için dosyaları indirin.')

# ---------------- 7. method ----------------
with tabs[6]:
    st.subheader('Yöntem')
    st.markdown(f'''
**Amaç.** Döşemealtı (Antalya) çevresindeki arsa ilanlarından arazi birim değerini (TL/m²) tahmin etmek.

**Veri.** 300 “Satılık Arsa” ilanı, Kasım–Aralık 2026, elle toplandı. Satıcı bilgisi saklanmadı; ilan numarası ve bağlantılar herkese açık depoda yer almaz.
**Öznitelikler (22).** İlan: alan, imar, emsal, gabari, tapu. Uzaktan algılama (Google Earth Engine, 250 m ortalama): NDVI, NDBI, MNDWI (Sentinel-2, Eylül–Aralık 2026, 10–20 m), gece ışığı (VIIRS), yükseklik ve eğim (SRTM 30 m), arazi örtüsü payları (ESA WorldCover 2021), yapılaşma değişimi (Dynamic World 2020–2026). Erişilebilirlik (OpenStreetMap, 13 Aralık 2026): ana yol, durak, okul, hastane, park, su ve Antalya merkezine uzaklık.
**Model.** Random Forest, XGBoost ve LightGBM karşılaştırıldı; en iyisi Random Forest. Hedef: log(TL/m²). Değerlendirme: 3 km bloklu uzamsal çapraz doğrulama.
**Çalışma zamanı.** Uygulama Google Earth Engine veya Google Maps çağırmaz; tüm raster ve vektör katmanları sunucuda saklanır. OpenStreetMap altlığı yalnızca isteğe bağlı arka plandır.
''')
    cmp_ = pd.DataFrame({'Model': ['Random Forest', 'LightGBM', 'XGBoost'], 'R² (iç içe CV)': [.715, .706, .701], 'RMSE (TL/m²)': [4284, 4350, 4383], 'Ort. mutlak yüzde hata (medyan)': ['%20', '%23', '%22']})
    st.table(cmp_)
    st.caption('Aktif modelin sabit parametreli CV skoru: ' + f'R² {META["metrics"]["R2"]:.3f}, RMSE {META["metrics"]["RMSE"]:,.0f} TL/m², tahminlerin %{META["metrics"]["within15"]:.0f}\'i ±%15 içinde. Karşılaştırma tablosundaki skorlar hiperparametre ayarı da test dışı bırakılarak (iç içe CV) hesaplandığı için daha temkinlidir.')
    shap = core.BACK.parent / 'docs' / 'shap_summary.png'
    if shap.exists(): st.image(str(shap), caption='SHAP özeti (Random Forest)', width=620)
    st.markdown('**Sınırlılıklar.** Fiyatlar istenen (ilan) fiyatlardır, gerçekleşen satışlar değildir. Örneklem küçüktür (300); tahminler özellikle ilan bulunmayan bölgelerde belirsizdir. Harita üzerindeki halkalı desenler, hastane mesafesi gibi güçlü özniteliklerin yarattığı model artefaktıdır.')
    st.markdown(f'**{DISCLAIMER}**')
