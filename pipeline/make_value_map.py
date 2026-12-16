import numpy as np, pandas as pd, geopandas as gpd, rasterio, joblib, matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from shapely.geometry import Point, LineString
from shapely import get_coordinates, segmentize

M = joblib.load('best_model.joblib'); feats = M['features']
d = pd.read_csv('regression_dataset.csv')
src = rasterio.open('feature_stack.tif'); A = src.read(); names = list(src.descriptions)
valid = ~np.isnan(A).any(0); rows, cols = np.where(valid)
xs, ys = rasterio.transform.xy(src.transform, rows, cols, offset='center'); xs, ys = np.array(xs), np.array(ys)

def tree(layer):                                         # nearest densified vertex, error < 15 m
    g = gpd.read_file(f'osm_{layer}.geojson').to_crs(32636).geometry
    pts = np.vstack([get_coordinates(segmentize(s, 25)) for s in g if not s.is_empty])
    return cKDTree(pts)
def dist(layer, x, y): return tree(layer).query(np.c_[x, y])[0]

# check against the distances used in training
chk = d.sample(100, random_state=1)
for l in ['road', 'school', 'hospital', 'water']:
    err = np.abs(dist(l, chk.x, chk.y) - chk[f'dist_{l}_m']); print(l, 'median diff m', round(float(np.median(err)), 1))

# reference parcel: Konut, 500 m2, Müstakil Tapulu, typical KAKS, gabari unknown
kaks = d[d.imar_durumu == 'Konut'].kaks.median()
print('reference KAKS', kaks)
X = pd.DataFrame(0.0, index=range(len(xs)), columns=feats)
for i, n in enumerate(names): X[n] = A[i][rows, cols]
for l in ['road', 'bus_stop', 'school', 'hospital', 'park', 'water']: X[f'dist_{l}_m'] = dist(l, xs, ys)
centre = gpd.GeoSeries([Point(30.7056, 36.8875)], crs=4326).to_crs(32636).iloc[0]
X['dist_centre_m'] = np.hypot(xs - centre.x, ys - centre.y)
X['m2'] = 500; X['kaks'] = kaks; X['gabari'] = -1
X['imar_durumu_Konut'] = 1; X['tapu_durumu_Müstakil Tapulu'] = 1
pred = np.exp(M['model'].predict(X[feats]))

def raster(vals, path):
    out = np.full(src.shape, np.nan, 'float32'); out[rows, cols] = vals
    prof = src.profile | dict(count=1, dtype='float32', nodata=np.nan, compress='lzw')
    with rasterio.open(path, 'w', **prof) as f: f.write(out, 1)
    return out
v = raster(pred, 'land_value_30m.tif')
med = np.median(pred); idx = raster(pred / med * 100, 'price_index_30m.tif')
print('cells', len(pred), 'median TL/m2', round(med), 'p5/p95', np.percentile(pred, [5, 95]).round())

ext = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
for arr, t, lab, fn, kw in [(v, 'Predicted land value, reference parcel (Konut, 500 m², TL/m²)', 'TL/m²', 'land_value_map.png', dict(cmap='YlOrRd')),
                            (idx, f'Land price index (study-area median = 100)', 'Index', 'price_index_map.png', dict(cmap='RdYlBu_r', vmin=40, vmax=200))]:
    fig, ax = plt.subplots(figsize=(8, 9)); im = ax.imshow(arr, extent=ext, **kw)
    ax.scatter(d.x, d.y, s=3, c='k', alpha=.4, label='Listings'); ax.legend(loc='lower right')
    plt.colorbar(im, ax=ax, shrink=.7, label=lab); ax.set_title(t, fontsize=10); ax.set_xlabel('Easting (m, UTM 36N)'); ax.set_ylabel('Northing (m)')
    plt.tight_layout(); plt.savefig(fn, dpi=180); plt.close()
