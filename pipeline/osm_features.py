# Google Colab: upload value_points_gee.csv, then run this whole file
import time, requests, pandas as pd, geopandas as gpd
from shapely.geometry import Point, LineString

d = pd.read_csv('value_points_gee.csv', dtype={'ilan_no': str})
pts = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.x, d.y), crs=32636)
bbox = f'{d.latitude.min()-.1},{d.longitude.min()-.1},{d.latitude.max()+.1},{d.longitude.max()+.1}'

layers = {
    'road':     ['way["highway"~"^(motorway|trunk|primary|secondary)$"]'],
    'bus_stop': ['node["highway"="bus_stop"]'],
    'school':   ['nwr["amenity"="school"]'],
    'hospital': ['nwr["amenity"~"^(hospital|clinic)$"]'],
    'park':     ['nwr["leisure"="park"]'],
    'water':    ['way["waterway"~"^(river|stream|canal)$"]', 'way["natural"="water"]'],
}

def download(filters):
    q = '[out:json][timeout:180];(' + ''.join(f'{f}({bbox});' for f in filters) + ');out geom;'
    for attempt in range(4):
        r = requests.post('https://overpass-api.de/api/interpreter', data={'data': q},
                          headers={'User-Agent': 'student-gis-project'}, timeout=200)
        if r.ok:
            return r.json()['elements']
        time.sleep(30)
    r.raise_for_status()

def shapes(e):
    if e['type'] == 'node':
        return [Point(e['lon'], e['lat'])]
    parts = [e] if e['type'] == 'way' else e.get('members', [])
    out = []
    for p in parts:
        c = [(n['lon'], n['lat']) for n in p.get('geometry', []) if n]
        if len(c) > 1:
            out.append(LineString(c))
    return out

for name, filters in layers.items():
    geoms = [g for e in download(filters) for g in shapes(e)]
    assert geoms, f'No OSM data for {name}'
    layer = gpd.GeoDataFrame(geometry=geoms, crs=4326).to_crs(32636)
    layer.to_file(f'osm_{name}.geojson', driver='GeoJSON')   # keep for the web app
    near = layer.sindex.nearest(pts.geometry, return_all=False, return_distance=True)
    pts[f'dist_{name}_m'] = near[1].round(1)
    print(name, len(geoms), 'features')
    time.sleep(10)

centre = gpd.GeoSeries([Point(30.7056, 36.8875)], crs=4326).to_crs(32636).iloc[0]  # Antalya centre
pts['dist_centre_m'] = pts.distance(centre).round(1)

pts.drop(columns='geometry').to_csv('regression_dataset.csv', index=False)
pts.to_file('value_points.gpkg', driver='GPKG')
pts.to_file('value_points.shp', encoding='utf-8')
print(pts.shape)
print(pts.filter(like='dist_').describe().round(0))
