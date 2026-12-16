// 1) Upload value_points.csv as an asset, then paste YOUR asset path here:
var points = ee.FeatureCollection('users/YOUR_NAME/value_points');

var area = points.geometry().convexHull().buffer(1000);
Map.centerObject(area, 11);

// Sentinel-2, clouds removed
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(area).filterDate('2026-09-01', '2026-12-13');

// RGB of one clear day (the handout wants the image date)
var best = ee.Image(s2.sort('CLOUDY_PIXEL_PERCENTAGE').first());
var day = best.date().format('YYYY-MM-dd');
print('RGB image date:', day);
var rgb = s2.filterDate(best.date().update({hour: 0, minute: 0, second: 0}),
                        best.date().update({hour: 23, minute: 59, second: 59}))
  .mosaic().clip(area);
Map.addLayer(rgb, {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'RGB');

// Indices (Sep-Dec 2026 median)
var clean = s2.map(function (img) {
  var scl = img.select('SCL');
  var ok = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11));
  return img.updateMask(ok);
}).median();
var ndvi = clean.normalizedDifference(['B8', 'B4']).rename('ndvi');
var ndbi = clean.normalizedDifference(['B11', 'B8']).rename('ndbi');
var mndwi = clean.normalizedDifference(['B3', 'B11']).rename('mndwi');

// Night lights, last 12 months
var night = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate('2025-10-01', '2026-10-01').select('avg_rad').median().rename('night_light');

// Height and slope
var srtm = ee.Image('USGS/SRTMGL1_003');
var elev = srtm.rename('elevation');
var slope = ee.Terrain.slope(srtm).rename('slope');

// Land cover (2021)
var lc = ee.ImageCollection('ESA/WorldCover/v200').first();
var built = lc.eq(50).rename('built_share');
var tree = lc.eq(10).rename('tree_share');
var crop = lc.eq(40).rename('crop_share');

// Built-up change, 2020 to 2026
function dw(start, end) {
  return ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
    .filterBounds(area).filterDate(start, end).select('built').mean();
}
var change = dw('2026-05-01', '2026-10-01').subtract(dw('2020-05-01', '2020-10-01'))
  .rename('built_change');

// Stack everything and average within 250 m
var stack = ee.Image.cat([ndvi, ndbi, mndwi, night, elev, slope, built, tree, crop, change])
  .toFloat()
  .focalMean(250, 'circle', 'meters');

var table = stack.reduceRegions({
  collection: points, reducer: ee.Reducer.first(), scale: 30, crs: 'EPSG:32636'
});

Export.table.toDrive({
  collection: table, description: 'gee_features', fileFormat: 'CSV',
  selectors: ['ilan_no', 'ndvi', 'ndbi', 'mndwi', 'night_light', 'elevation', 'slope',
              'built_share', 'tree_share', 'crop_share', 'built_change']
});
// Rasters for the map and the app (so it never calls GEE while running)
Export.image.toDrive({
  image: stack.clip(area), description: 'feature_stack', region: area,
  scale: 30, crs: 'EPSG:32636', maxPixels: 1e9
});
Export.image.toDrive({
  image: rgb.select(['B4', 'B3', 'B2']), description: 'sentinel2_rgb', region: area,
  scale: 10, crs: 'EPSG:32636', maxPixels: 1e9
});
