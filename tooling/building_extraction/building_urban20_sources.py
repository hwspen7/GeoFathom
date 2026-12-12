"""Versioned Massachusetts urban development AOIs; no test selection.

Approximate manually selected neighbourhood centres, not verified land-use
labels. The entire fixed window is retained, regardless of prediction or
reference density. 2025 tile service is a rendered RGB product, not raw native
GeoTIFF. Massachusetts cities are regional coverage, not global independence.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

# id, region, intended scene, longitude, latitude, tile LOD, side in pixels.
SITES = (
    (
        "cambridge-kendall",
        "greater-boston",
        "commercial",
        -71.087,
        42.363,
        18,
        2048,
    ),
    ("cambridge-campus", "greater-boston", "campus", -71.118, 42.375, 18, 2048),
    (
        "somerville-residential",
        "greater-boston",
        "residential",
        -71.105,
        42.389,
        19,
        1024,
    ),
    (
        "medford-residential",
        "greater-boston",
        "residential",
        -71.111,
        42.416,
        19,
        1024,
    ),
    (
        "waltham-commercial",
        "greater-boston",
        "commercial",
        -71.255,
        42.383,
        18,
        2048,
    ),
    (
        "burlington-retail",
        "greater-boston",
        "commercial",
        -71.213,
        42.483,
        18,
        2048,
    ),
    ("bedford-airfield", "greater-boston", "public", -71.290, 42.471, 18, 2048),
    (
        "everett-industrial",
        "greater-boston",
        "industrial",
        -71.052,
        42.402,
        18,
        2048,
    ),
    (
        "worcester-downtown",
        "worcester",
        "commercial",
        -71.802,
        42.263,
        18,
        2048,
    ),
    ("worcester-campus", "worcester", "campus", -71.807, 42.274, 18, 2048),
    (
        "worcester-residential",
        "worcester",
        "residential",
        -71.819,
        42.285,
        19,
        1024,
    ),
    (
        "worcester-industrial",
        "worcester",
        "industrial",
        -71.786,
        42.244,
        18,
        2048,
    ),
    ("auburn-retail", "worcester", "commercial", -71.833, 42.204, 18, 2048),
    (
        "springfield-downtown",
        "springfield",
        "commercial",
        -72.588,
        42.103,
        18,
        2048,
    ),
    ("springfield-campus", "springfield", "campus", -72.559, 42.102, 18, 2048),
    (
        "springfield-residential",
        "springfield",
        "residential",
        -72.556,
        42.122,
        19,
        1024,
    ),
    (
        "west-springfield-industrial",
        "springfield",
        "industrial",
        -72.621,
        42.121,
        18,
        2048,
    ),
    (
        "chicopee-industrial",
        "springfield",
        "industrial",
        -72.576,
        42.171,
        18,
        2048,
    ),
    ("lowell-downtown", "lowell", "commercial", -71.311, 42.645, 18, 2048),
    ("lowell-campus", "lowell", "campus", -71.332, 42.655, 18, 2048),
    ("lowell-residential", "lowell", "residential", -71.318, 42.631, 19, 1024),
    (
        "chelmsford-industrial",
        "lowell",
        "industrial",
        -71.352,
        42.611,
        18,
        2048,
    ),
    (
        "new-bedford-downtown",
        "south-coast",
        "commercial",
        -70.926,
        41.636,
        18,
        2048,
    ),
    (
        "fall-river-industrial",
        "south-coast",
        "industrial",
        -71.137,
        41.729,
        18,
        2048,
    ),
    (
        "worcester-park-control",
        "worcester",
        "background",
        -71.848,
        42.261,
        19,
        1024,
    ),
    (
        "springfield-park-control",
        "springfield",
        "background",
        -72.570,
        42.072,
        19,
        1024,
    ),
)
IMAGERY = "https://tiles.arcgis.com/tiles/hGdibHYSPO59RG1h/arcgis/rest/services/Massachusetts_Aerial_Imagery_2025/MapServer"
LABELS = "https://services1.arcgis.com/hGdibHYSPO59RG1h/ArcGIS/rest/services/Building_Structures/FeatureServer/0"
IMAGERY_INFO = (
    "https://www.mass.gov/info-details/massgis-data-2025-aerial-imagery"
)
LABEL_INFO = (
    "https://www.mass.gov/info-details/massgis-data-building-structures-2-d"
)
