-- Valid-pixel mean vs AVG(tile mean) — disposable PostGIS 3.x check.
-- Tile A (clipped): 1 valid pixel @ 100. Tile B (clipped): 9 valid pixels @ 0.
-- Wrong AVG(tile mean) = 50; valid-pixel aggregation = 10 total (mean 10).

BEGIN;

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS postgis_raster;

DROP TABLE IF EXISTS dem, watersheds, dem_nodata CASCADE;

CREATE TABLE dem (rid serial PRIMARY KEY, rast raster);
CREATE TABLE watersheds (id int PRIMARY KEY, geom geometry(Polygon, 4326));

-- Tile A: 3×3, one interior valid cell (100), remainder NoData (-9999)
INSERT INTO dem (rast) VALUES (
  ST_SetValues(
    ST_AddBand(
      ST_MakeEmptyRaster(3, 3, 0, 3, 1, -1, 0, 0, 4326),
      '32BF'::text,
      0::float8,
      -9999::float8
    ),
    1, 1, 1,
    ARRAY[[100::float8, -9999::float8, -9999::float8],
           [-9999::float8, -9999::float8, -9999::float8],
           [-9999::float8, -9999::float8, -9999::float8]]::float8[][]
  )
);

-- Tile B: 3×3 shifted east; nine valid zeros
INSERT INTO dem (rast) VALUES (
  ST_SetValues(
    ST_AddBand(
      ST_MakeEmptyRaster(3, 3, 3, 3, 1, -1, 0, 0, 4326),
      '32BF'::text,
      0::float8,
      -9999::float8
    ),
    1, 1, 1,
    ARRAY[[0::float8, 0, 0], [0, 0, 0], [0, 0, 0]]::float8[][]
  )
);

-- Separate watershed polygons clip one tile each (no single polygon spanning both)
INSERT INTO watersheds VALUES
  (1, ST_MakeEnvelope(0, 0, 3, 3, 4326)),
  (2, ST_MakeEnvelope(3, 0, 6, 3, 4326));

-- Per-tile valid pixel counts inside each watershed
DO $$
DECLARE
  c1 int; c2 int; v1 float8;
BEGIN
  SELECT (stats).count, (stats).sum INTO c1, v1
  FROM watersheds w
  JOIN dem d ON ST_Intersects(d.rast, w.geom)
  CROSS JOIN LATERAL (
    SELECT ST_SummaryStats(ST_Clip(d.rast, w.geom, TRUE), 1, TRUE) AS stats
  ) s
  WHERE w.id = 1 AND d.rid = 1;

  SELECT (stats).count INTO c2
  FROM watersheds w
  JOIN dem d ON d.rid = 2 AND ST_Intersects(d.rast, w.geom)
  CROSS JOIN LATERAL (
    SELECT ST_SummaryStats(ST_Clip(d.rast, w.geom, TRUE), 1, TRUE) AS stats
  ) s
  WHERE w.id = 2;

  IF c1 IS DISTINCT FROM 1 OR v1 IS DISTINCT FROM 100 THEN
    RAISE EXCEPTION 'tile A fixture: expected 1 valid pixel @ 100, got count % sum %', c1, v1;
  END IF;
  IF c2 IS DISTINCT FROM 9 THEN
    RAISE EXCEPTION 'tile B fixture: expected 9 valid pixels, got %', c2;
  END IF;
END $$;

-- Wrong: equal weight per contributing tile mean (50)
WITH per_tile AS (
  SELECT w.id,
         (ST_SummaryStats(ST_Clip(d.rast, w.geom, TRUE), 1, TRUE)).mean AS tile_mean
  FROM watersheds w
  JOIN dem d ON d.rid = w.id AND ST_Intersects(d.rast, w.geom)
)
SELECT ROUND(AVG(tile_mean)::numeric, 2) AS wrong_avg FROM per_tile;

DO $$
DECLARE wavg numeric;
BEGIN
  WITH per_tile AS (
    SELECT (ST_SummaryStats(ST_Clip(d.rast, w.geom, TRUE), 1, TRUE)).mean AS tile_mean
    FROM watersheds w
    JOIN dem d ON d.rid = w.id AND ST_Intersects(d.rast, w.geom)
  )
  SELECT ROUND(AVG(tile_mean)::numeric, 2) INTO wavg FROM per_tile;
  IF wavg IS DISTINCT FROM 50 THEN
    RAISE EXCEPTION 'wrong_avg expected 50, got %', wavg;
  END IF;
END $$;

-- Correct: sum/count of all valid pixels across both tiles (mean 10, count 10)
SELECT
  ROUND((SUM((stats).sum) / NULLIF(SUM((stats).count), 0))::numeric, 2) AS valid_pixel_mean,
  SUM((stats).count)::int AS valid_pixels
FROM watersheds w
JOIN dem d ON d.rid = w.id AND ST_Intersects(d.rast, w.geom)
CROSS JOIN LATERAL (
  SELECT ST_SummaryStats(ST_Clip(d.rast, w.geom, TRUE), 1, TRUE) AS stats
) AS clip_stats;

DO $$
DECLARE vmean numeric; vcnt int;
BEGIN
  SELECT
    ROUND((SUM((stats).sum) / NULLIF(SUM((stats).count), 0))::numeric, 2),
    SUM((stats).count)::int
  INTO vmean, vcnt
  FROM watersheds w
  JOIN dem d ON d.rid = w.id AND ST_Intersects(d.rast, w.geom)
  CROSS JOIN LATERAL (
    SELECT ST_SummaryStats(ST_Clip(d.rast, w.geom, TRUE), 1, TRUE) AS stats
  ) AS clip_stats;

  IF vmean IS DISTINCT FROM 10 OR vcnt IS DISTINCT FROM 10 THEN
    RAISE EXCEPTION 'valid-pixel aggregate expected mean 10 count 10, got % %', vmean, vcnt;
  END IF;
END $$;

-- Tile boundary: left watershed only → mean 100, one pixel
SELECT ROUND(
  (SUM((stats).sum) / NULLIF(SUM((stats).count), 0))::numeric,
  2
) AS left_only_mean,
  SUM((stats).count)::int AS left_only_pixels
FROM watersheds w
JOIN dem d ON d.rid = w.id AND ST_Intersects(d.rast, w.geom)
CROSS JOIN LATERAL (
  SELECT ST_SummaryStats(ST_Clip(d.rast, w.geom, TRUE), 1, TRUE) AS stats
) AS clip_stats
WHERE w.id = 1;

-- No intersection: clip away from both tiles yields no valid pixels
SELECT COALESCE(SUM((stats).count), 0)::int AS pixels
FROM dem d
CROSS JOIN LATERAL (
  SELECT ST_SummaryStats(
    ST_Clip(d.rast, ST_MakeEnvelope(10, 10, 12, 12, 4326), TRUE),
    1,
    TRUE
  ) AS stats
) AS clip_stats;

-- All-NoData tile contributes zero valid pixels
CREATE TABLE dem_nodata (rid serial PRIMARY KEY, rast raster);
INSERT INTO dem_nodata (rast) VALUES (
  ST_AddBand(
    ST_MakeEmptyRaster(3, 3, 9, 3, 1, -1, 0, 0, 4326),
    '32BF'::text,
    0::float8,
    -9999::float8
  )
);
SELECT COALESCE(SUM((stats).sum), 0)::float8 AS nodata_value_sum
FROM dem_nodata d
CROSS JOIN LATERAL (
  SELECT ST_SummaryStats(ST_Clip(d.rast, ST_MakeEnvelope(9, 0, 12, 3, 4326), TRUE), 1, TRUE) AS stats
) AS clip_stats;

DO $$
DECLARE vsum float8;
BEGIN
  SELECT COALESCE(SUM((stats).sum), 0) INTO vsum
  FROM dem_nodata d
  CROSS JOIN LATERAL (
    SELECT ST_SummaryStats(ST_Clip(d.rast, ST_MakeEnvelope(9, 0, 12, 3, 4326), TRUE), 1, TRUE) AS stats
  ) AS clip_stats;
  IF vsum IS DISTINCT FROM 0 THEN
    RAISE EXCEPTION 'all-NoData tile should not contribute value mass, got %', vsum;
  END IF;
END $$;

ROLLBACK;