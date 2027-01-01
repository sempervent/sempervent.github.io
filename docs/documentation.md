---
title: Writing — pick by problem
description: Problem-oriented entry to tutorials, references, and essays on geospatial data and infrastructure.
---

# Writing

What are you trying to do? Start with a concrete page, then branch.

| If you are trying to… | Start here | Next distinction |
| --- | --- | --- |
| Fix a slow map query | [PostGIS geometry indexing](tutorials/database-data-engineering/postgis-geometry-indexing.md) | [Raster tile indexing](tutorials/database-data-engineering/postgis-raster-indexing.md) versus geometry predicates |
| Summarize elevation per watershed | [Raster–vector workflows](tutorials/database-data-engineering/postgis-raster-vector-workflows.md) | Valid-pixel counts versus averaging tile means |
| Choose a storage format | [Geospatial file format choices](deep-dives/geospatial-file-format-choices.md) | [GeoParquet metadata](best-practices/database-data/geoparquet.md) versus [GeoParquet with Polars](tutorials/database-data-engineering/geoparquet-with-polars.md) |
| Stand up a small Kubernetes lab | [RKE2 on Raspberry Pi](tutorials/docker-infrastructure/rke2-raspberry-pi.md) | Lab assumptions and recovery in the same guide |
| Build something strange | [Redis Streams + Web MIDI](tutorials/just-for-fun/redis-midi-music.md) or [PostGIS + WebGL art](tutorials/just-for-fun/postgis-webgl-art.md) | Audio versus visual output |

## Browse by format

| Format | Index |
| --- | --- |
| Patterns and trade-offs | [Best practices](best-practices/index.md) |
| Step-by-step builds | [Tutorials](tutorials/index.md) |
| Longer essays | [Deep dives](deep-dives/index.md) |
| Odd / creative builds | [Just for Fun](tutorials/just-for-fun/index.md) |

**[Anti-patterns](anti-patterns.md)** — shortcuts that tend to fail.

**[Recent additions](whats-new.md)**

## Sustained reading

[Architectural compass](start-here-architectural-paths.md) — choose a path when you want a sequence, not a single answer.

## Full topic directory

Use the **Writing** tab navigation for the complete tree, or search. Every article should be reachable from an index above; if search fails, open [best practices](best-practices/index.md) or [tutorials](tutorials/index.md) and drill down.