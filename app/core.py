"""Backend logic of the land valuation app. Nothing here calls GEE, Google Maps or any web API."""
import json, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error

BACK = Path(__file__).resolve().parent.parent / 'backend'
BANDS = ['ndvi', 'ndbi', 'mndwi', 'night_light', 'elevation', 'slope', 'built_share', 'tree_share', 'crop_share', 'built_change']
LAYERS = ['road', 'bus_stop', 'school', 'hospital', 'park', 'water']
DIST = [f'dist_{l}_m' for l in LAYERS] + ['dist_centre_m']
IMAR = ['Konut', 'Villa', 'Tarla', 'Ticari', 'Sanayi', 'Karma', 'Bağ-Bahçe']
TAPU = ['Müstakil Tapulu', 'Hisseli Tapulu']
FEATS = ['m2', 'kaks', 'gabari'] + BANDS + DIST + [f'imar_durumu_{i}' for i in sorted(IMAR)] + [f'tapu_durumu_{t}' for t in sorted(TAPU)]
CENTRE = (30.7056, 36.8875)                     # Antalya centre (lon, lat)
TOL = 0.15                                      # +-15 % = "makul"
RF_PARAMS = dict(n_estimators=600, min_samples_leaf=2, max_features=0.8, max_depth=8, random_state=42, n_jobs=-1)
TO_UTM = Transformer.from_crs(4326, 32636, always_xy=True)
TO_WGS = Transformer.from_crs(32636, 4326, always_xy=True)
TO_MERC = Transformer.from_crs(4326, 3857, always_xy=True)

def load_backend():
    s = np.load(BACK / 'stack.npz'); g = np.load(BACK / 'grid.npz')
    trees, verts = {}, {}
    o = np.load(BACK / 'osm_vertices.npz')
    for l in LAYERS: verts[l] = o[l]; trees[l] = cKDTree(o[l])
    return dict(stack=s['data'], left=float(s['left']), top=float(s['top']), res=float(s['res']),
                grid={k: g[k] for k in g.files}, verts=verts, trees=trees,
                listings=pd.read_csv(BACK / 'listings_public.csv'), meta=json.load(open(BACK / 'model_meta.json')))

def block_ids(x, y): return (np.floor(np.asarray(x) / 3000).astype(int).astype(str) + '_' + np.floor(np.asarray(y) / 3000).astype(int).astype(str))

def sample_stack(B, x, y):
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    c = ((x - B['left']) // B['res']).astype(int); r = ((B['top'] - y) // B['res']).astype(int)
    ok = (r >= 0) & (r < B['stack'].shape[1]) & (c >= 0) & (c < B['stack'].shape[2])
    out = np.full((len(x), len(BANDS)), np.nan, 'float32')
    out[ok] = B['stack'][:, r[ok], c[ok]].T
    return out

def distances(B, x, y, extra=None):
    """Distance to the nearest OSM object per layer; `extra` = {layer: [(x, y), ...]} adds new objects (scenarios)."""
    x, y = np.atleast_1d(x), np.atleast_1d(y); pts = np.c_[x, y]
    out = {}
    for l in LAYERS:
        d = B['trees'][l].query(pts)[0]
        if extra and extra.get(l):
            d = np.minimum(d, cKDTree(np.array(extra[l])).query(pts)[0])
        out[f'dist_{l}_m'] = d
    cx, cy = TO_UTM.transform(*CENTRE)
    out['dist_centre_m'] = np.hypot(x - cx, y - cy)
    return out

def location_features(B, lon, lat, extra=None):
    """All location features for points given in WGS84. Rows outside the study area contain NaN."""
    lon, lat = np.atleast_1d(lon).astype(float), np.atleast_1d(lat).astype(float)
    x, y = TO_UTM.transform(lon, lat)
    F = pd.DataFrame(sample_stack(B, x, y), columns=BANDS)
    for k, v in distances(B, x, y, extra).items(): F[k] = v
    F['x'], F['y'] = x, y
    return F

def design(F, m2, imar, kaks, gabari, tapu):
    """Model input matrix. `F` = location features; parcel attributes may be scalars or arrays."""
    X = pd.DataFrame(0.0, index=F.index, columns=FEATS)
    for c in BANDS + DIST: X[c] = F[c].values
    X['m2'] = m2; X['kaks'] = np.where(pd.isna(kaks), -1, kaks); X['gabari'] = np.where(pd.isna(gabari) | (np.asarray(gabari) == 0), -1, gabari)
    imar, tapu = np.broadcast_to(np.asarray(imar, dtype=object), len(F)), np.broadcast_to(np.asarray(tapu, dtype=object), len(F))
    for i in IMAR: X[f'imar_durumu_{i}'] = (imar == i).astype(float)
    for t in TAPU: X[f'tapu_durumu_{t}'] = (tapu == t).astype(float)
    return X[FEATS]

def predict(model, X): return np.exp(model.predict(X))

def label(asking, predicted):
    r = asking / predicted - 1
    return ('Ucuz' if r < -TOL else 'Pahalı' if r > TOL else 'Makul'), r

def grid_predict(B, model, m2, imar, kaks, gabari, tapu, dist_override=None):
    g = B['grid']; F = pd.DataFrame({c: g[c] for c in BANDS + DIST})
    if dist_override is not None:
        for k, v in dist_override.items(): F[k] = v
    return predict(model, design(F, m2, imar, kaks, gabari, tapu))

def to_image(B, values, vmin, vmax, cmap):
    """Scatter grid values to a Web-Mercator raster and colour it (RGBA uint8)."""
    g = B['grid']; H, W = [int(v) for v in g['shape']]
    img = np.full((H, W), np.nan, 'float32'); img[g['row'], g['col']] = values
    rgba = (cmap(np.clip((img - vmin) / (vmax - vmin), 0, 1)) * 255).astype('uint8')
    rgba[np.isnan(img)] = 0
    return rgba

def grid_bounds_ll(B):
    l, b, r, t = B['grid']['extent']
    t3 = Transformer.from_crs(3857, 4326, always_xy=True)
    (w, s), (e, n) = t3.transform(l, b), t3.transform(r, t)
    return [[s, w], [n, e]]

# ---------- model training / spatial CV ----------
def spatial_cv(X, y_log, x, y, n_splits=5):
    blocks = block_ids(x, y); pred = np.zeros(len(y_log))
    for tr, te in GroupKFold(n_splits, shuffle=True, random_state=42).split(X, y_log, blocks):
        m = RandomForestRegressor(**RF_PARAMS).fit(X.iloc[tr], y_log.iloc[tr]); pred[te] = m.predict(X.iloc[te])
    return pred

def metrics(true_unit, pred_log):
    p = np.exp(pred_log)
    return dict(R2=float(r2_score(true_unit, p)), RMSE=float(mean_squared_error(true_unit, p) ** .5),
                within15=float(np.mean(np.abs(p / true_unit - 1) <= TOL) * 100), n=int(len(p)))

def training_matrix(D):
    F = D[BANDS + DIST]
    return design(F.reset_index(drop=True), D.m2.values, D.imar_durumu.values, D.kaks.values, D.gabari.values, D.tapu_durumu.values), np.log(D.unit_tl_m2.reset_index(drop=True))

def train(D, version, note):
    D = D.reset_index(drop=True); X, y = training_matrix(D)
    oof = spatial_cv(X, y, D.x, D.y); met = metrics(D.unit_tl_m2, oof)
    model = RandomForestRegressor(**RF_PARAMS).fit(X, y)
    D = D.assign(pred_oof=np.exp(oof).round(0))
    meta = dict(version=version, date=dt.datetime.now().strftime('%Y-%m-%d %H:%M'), model='Random Forest', params=RF_PARAMS | {'n_jobs': None},
                n_train=len(D), cv='5-fold spatial block CV (3 km blocks)', metrics=met, note=note)
    return model, D, meta
