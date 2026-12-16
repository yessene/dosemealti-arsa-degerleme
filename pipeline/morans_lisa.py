import geopandas as gpd, numpy as np, matplotlib.pyplot as plt
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local

g = gpd.read_file('value_points.gpkg')
w = KNN.from_dataframe(g, k=8); w.transform = 'r'
np.random.seed(42)
for name, y in [('unit_tl_m2', g.unit_tl_m2), ('log(unit_tl_m2)', np.log(g.unit_tl_m2))]:
    m = Moran(y, w, permutations=999)
    print(f'{name}: I={m.I:.3f}  p={m.p_sim:.3f}  z={m.z_sim:.1f}')

lisa = Moran_Local(np.log(g.unit_tl_m2), w, permutations=999, seed=42)
labels = {1: 'High-High', 2: 'Low-High', 3: 'Low-Low', 4: 'High-Low'}
g['lisa'] = [labels[q] if p < .05 else 'Not significant' for q, p in zip(lisa.q, lisa.p_sim)]
print(g.lisa.value_counts())
colors = {'Not significant': '#cccccc', 'High-High': '#d7191c', 'Low-Low': '#2c7bb6',
          'Low-High': '#abd9e9', 'High-Low': '#fdae61'}
fig, ax = plt.subplots(figsize=(8, 9))
for k, c in colors.items():
    s = g[g.lisa == k]
    if len(s): s.plot(ax=ax, color=c, markersize=22, label=f'{k} ({len(s)})')
ax.legend(); ax.set_title('LISA clusters, log(TL/m²), k=8, p<0.05'); ax.set_aspect('equal')
ax.set_xlabel('Easting (m, UTM 36N)'); ax.set_ylabel('Northing (m)')
plt.tight_layout(); plt.savefig('lisa_map.png', dpi=200)
