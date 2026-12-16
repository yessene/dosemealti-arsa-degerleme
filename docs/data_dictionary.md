# Data dictionary

All GEE features are averaged within 250 m (focal mean) and sampled at 30 m.

| Column | Unit | Description | Source, date, resolution |
|---|---|---|---|
| ilan_no | id | Listing number (PRIVATE, remove before publishing) | Sahibinden listing, manual |
| ilan_tarihi | date | Listing date | Listing |
| mahalle | text | Neighbourhood | Listing |
| imar_durumu | category | Zoning | Listing |
| m2 | m² | Parcel area | Listing |
| fiyat_tl | TL | Asking price (never a model input) | Listing |
| unit_tl_m2 | TL/m² | TARGET: fiyat_tl / m2 | Computed |
| kaks | ratio | Floor area ratio (emsal); blank = not stated | Listing |
| gabari | m | Height limit; blank = not stated | Listing |
| tapu_durumu | category | Title deed type | Listing |
| kimden | category | Seller type | Listing |
| latitude | degrees | WGS84 | Manual map location |
| longitude | degrees | WGS84 | Manual map location |
| x | m | Easting, EPSG:32636 | Computed |
| y | m | Northing, EPSG:32636 | Computed |
| ndvi | index | Vegetation index | Sentinel-2 SR Harmonized, cloud-masked median 2026-09-01 to 2026-12-13, 10-20 m |
| ndbi | index | Built-up index | Sentinel-2 SR Harmonized, cloud-masked median 2026-09-01 to 2026-12-13, 10-20 m |
| mndwi | index | Water index | Sentinel-2 SR Harmonized, cloud-masked median 2026-09-01 to 2026-12-13, 10-20 m |
| night_light | nW/cm²/sr | Night lights | VIIRS monthly VCMSLCFG, median 2025-10 to 2026-09, ~500 m |
| elevation | m | Height | SRTM GL1, 2000, 30 m |
| slope | degrees | Terrain slope | SRTM GL1, 2000, 30 m |
| built_share | 0-1 | Built-up share | ESA WorldCover v200, 2021, 10 m |
| tree_share | 0-1 | Tree share | ESA WorldCover v200, 2021, 10 m |
| crop_share | 0-1 | Cropland share | ESA WorldCover v200, 2021, 10 m |
| built_change | probability difference | Built probability May-Sep 2026 minus May-Sep 2020 | Dynamic World V1, 10 m |
| dist_road_m | m | Straight-line distance to nearest main road | OpenStreetMap via Overpass, downloaded 2026-12-13, vector |
| dist_bus_stop_m | m | Straight-line distance to nearest bus stop | OpenStreetMap via Overpass, downloaded 2026-12-13, vector |
| dist_school_m | m | Straight-line distance to nearest school | OpenStreetMap via Overpass, downloaded 2026-12-13, vector |
| dist_hospital_m | m | Straight-line distance to nearest hospital or clinic | OpenStreetMap via Overpass, downloaded 2026-12-13, vector |
| dist_park_m | m | Straight-line distance to nearest park | OpenStreetMap via Overpass, downloaded 2026-12-13, vector |
| dist_water_m | m | Straight-line distance to nearest river, stream, canal or water body | OpenStreetMap via Overpass, downloaded 2026-12-13, vector |
| dist_centre_m | m | Straight-line distance to Antalya centre (36.8875, 30.7056) | Computed |
