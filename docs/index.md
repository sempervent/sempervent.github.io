---
hide:
  - toc
title: Joshua N. Grant — geospatial systems and data
description: Start with a slow PostGIS query, Parquet repair, or terrain-to-shader experiments — then browse projects and writing.
---

<div class="home-page" markdown="1">

# Geospatial systems, data, and strange machinery

I'm Joshua Grant. I build systems for working with maps, rasters, and large datasets. Sometimes the elevation data ends up in a WebGL shader.

## Start here

- **[Diagnose a slow PostGIS query](tutorials/database-data-engineering/postgis-geometry-indexing.md)** — Read the plan first, then decide whether the database or the client is the bottleneck.
- **[Scan and repair Parquet files with PARQONAUT](projects/parqonaut.md)** — `prqnt` on disk or object storage, or the HTTP scan API.
- **[Turn elevation data into glitch art](tutorials/just-for-fun/postgis-webgl-art.md)** — One DEM value traced into a fragment shader.

## Current work {#current-work}

--8<-- "_generated/home-current-work.md"

[All projects](projects/index.md)

## Selected writing

- [PostGIS geometry indexing](tutorials/database-data-engineering/postgis-geometry-indexing.md) · [Raster–vector workflows](tutorials/database-data-engineering/postgis-raster-vector-workflows.md)
- [GeoParquet metadata](best-practices/database-data/geoparquet.md) · [Parquet repair patterns](best-practices/database-data/parquet.md)
- [Writing index — pick by problem](documentation.md) · [Just for Fun](tutorials/just-for-fun/index.md)

## Contact

[jngrant@live.com](mailto:jngrant@live.com) · [@sempervent](https://github.com/sempervent) · [LinkedIn](https://linkedin.com/in/joshuanagrant)

Personal site — not an ORNL publication. [About](about.md) · [Contact](getting-started.md)

</div>