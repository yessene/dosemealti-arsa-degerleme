"""Offline step: packs rasters, OSM layers and the model into ../backend so the app needs no external service.
Inputs (private folder): regression_dataset.csv, feature_stack.tif, osm_*.geojson"""
import sys, json, joblib, numpy as np, pandas as pd, geopandas as gpd, rasterio
from pathlib import Path
from shapely import get_coordinates, segmentize
from pyproj import Transformer
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'app'))
import core

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else '.'); OUT = core.BACK; OUT.mkdir(exist_ok=True)
r = rasterio.open(SRC / 'feature_stack.tif'); A = r.read().astype('float32')
np.savez_compressed(OUT / 'stack.npz', data=A, left=r.bounds.left, top=r.bounds.top, res=r.res[0])

verts = {}
for l in core.LAYERS:
    g = gpd.read_file(SRC / f'osm_{l}.geojson').to_crs(32636).geometry
    verts[l] = np.unique(np.round(np.vstack([get_coordinates(segmentize(s, 25)) for s in g if not s.is_empty]), 1), axis=0)
np.savez_compressed(OUT / 'osm_vertices.npz', **verts)

# 110 m Web-Mercator grid (about 90 m on the ground) used for maps, the price index and scenarios
CELL = 110.0
corner = [Transformer.from_crs(32636, 3857, always_xy=True).transform(x, y) for x in (r.bounds.left, r.bounds.right) for y in (r.bounds.bottom, r.bounds.top)]
L, R = min(c[0] for c in corner), max(c[0] for c in corner); Bt, T = min(c[1] for c in corner), max(c[1] for c in corner)
W, H = int((R - L) // CELL) + 1, int((T - Bt) // CELL) + 1
cc, rr = np.meshgrid(np.arange(W), np.arange(H)); cc, rr = cc.ravel(), rr.ravel()
mx, my = L + (cc + .5) * CELL, T - (rr + .5) * CELL
lon, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(mx, my)
ux, uy = core.TO_UTM.transform(lon, lat)
B = dict(stack=A, left=r.bounds.left, top=r.bounds.top, res=r.res[0], trees={l: __import__('scipy.spatial', fromlist=['x']).cKDTree(verts[l]) for l in core.LAYERS})
S = core.sample_stack(B, ux, uy); ok = ~np.isnan(S).any(1)
D = core.distances(B, ux[ok], uy[ok])
np.savez_compressed(OUT / 'grid.npz', row=rr[ok], col=cc[ok], lon=lon[ok], lat=lat[ok], x=ux[ok], y=uy[ok], shape=np.array([H, W]),
                    extent=np.array([L, Bt, R, T]), **{b: S[ok, i] for i, b in enumerate(core.BANDS)}, **D)

# public dataset (no listing number, no URL, no seller info) + model
d = pd.read_csv(SRC / 'regression_dataset.csv')
pub = d.drop(columns=['ilan_no', 'kimden', 'mahalle']).rename(columns={'ilan_tarihi': 'date'})
pub.insert(0, 'id', [f'P{i+1:03d}' for i in range(len(pub))])
model, pub, meta = core.train(pub, 'v1.0', 'Initial model, 300 listings (Nov-Dec 2026)')
pub.to_csv(OUT / 'listings_public.csv', index=False); joblib.dump(model, OUT / 'model.joblib', compress=3)
json.dump(meta, open(OUT / 'model_meta.json', 'w'), indent=1, ensure_ascii=False)
print(meta['metrics'], len(pub), 'listings', len(rr[ok]), 'grid cells')
