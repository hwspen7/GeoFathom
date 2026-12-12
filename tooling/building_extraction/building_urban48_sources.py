"""48 fixed Massachusetts development scene intentions; not label-verified."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath
    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

SITES=(
    ("residential-somerville","boston","residential",-71.105,42.389,18,2048),
    ("residential-worcester-west","worcester","residential",-71.836,42.282,18,2048),
    ("residential-springfield-east","springfield","residential",-72.533,42.119,18,2048),
    ("residential-quincy","south-shore","residential",-70.997,42.251,18,2048),
    ("residential-salem","north-shore","residential",-70.912,42.527,18,2048),
    ("dense-west-end","boston","dense",-71.068,42.3658,18,2048),
    ("dense-lawrence","merrimack","dense",-71.161,42.71,18,2048),
    ("dense-lowell-central","lowell","dense",-71.311,42.645,18,2048),
    ("dense-worcester-main","worcester","dense",-71.81,42.25,18,2048),
    ("dense-fall-river","south-coast","dense",-71.148,41.706,18,2048),
    ("commercial-kendall","boston","commercial",-71.087,42.363,18,2048),
    ("commercial-financial","boston","commercial",-71.054,42.356,19,1024),
    ("commercial-springfield-center","springfield","commercial",-72.588,42.103,19,1024),
    ("commercial-natick-retail","metrowest","commercial",-71.348,42.3,18,2048),
    ("commercial-new-bedford-center","south-coast","commercial",-70.926,41.636,18,2048),
    ("industrial-everett","boston","industrial",-71.052,42.402,18,2048),
    ("industrial-worcester-south","worcester","industrial",-71.786,42.244,18,2048),
    ("industrial-west-springfield","springfield","industrial",-72.621,42.121,18,2048),
    ("industrial-fall-river-north","south-coast","industrial",-71.137,41.729,18,2048),
    ("industrial-devens","central-ma","industrial",-71.61,42.545,18,2048),
    ("industrial-westborough","metrowest","industrial",-71.616,42.29,18,2048),
    ("campus-harvard","boston","campus",-71.118,42.375,18,2048),
    ("campus-wpi","worcester","campus",-71.807,42.274,18,2048),
    ("campus-umass-amherst","pioneer-valley","campus",-72.5215,42.393,18,2048),
    ("campus-umass-dartmouth","south-coast","campus",-71.005,41.628,18,2048),
    ("hospital-longwood","boston","hospital",-71.106,42.336,18,2048),
    ("hospital-umass-memorial","worcester","hospital",-71.76,42.278,18,2048),
    ("hospital-baystate","springfield","hospital",-72.605,42.121,18,2048),
    ("hospital-south-shore","south-shore","hospital",-70.955,42.175,18,2048),
    ("traditional-beacon-hill","boston","traditional",-71.064,42.3583,18,2048),
    ("traditional-back-bay","boston","traditional",-71.0888,42.354,18,2048),
    ("traditional-salem-historic","north-shore","traditional",-70.896,42.52,18,2048),
    ("traditional-northampton","pioneer-valley","traditional",-72.63,42.319,18,2048),
    ("transport-logan","boston","transport",-71.018,42.365,17,2048),
    ("transport-south-station","boston","transport",-71.0552,42.3501,19,1024),
    ("transport-hanscom","metrowest","transport",-71.29,42.471,17,2048),
    ("transport-worcester-station","worcester","transport",-71.794,42.2606,19,1024),
    ("sports-gillette","south-shore","sports",-71.265,42.091,17,2048),
    ("sports-fenway","boston","sports",-71.097,42.346,19,2048),
    ("sports-bcec","boston","sports",-71.046,42.346,18,2048),
    ("sports-tsongas","lowell","sports",-71.313,42.651,19,1024),
    ("shadow-brookline","boston","shadow",-71.138,42.331,18,2048),
    ("shadow-andover","merrimack","shadow",-71.144,42.656,18,2048),
    ("shadow-longmeadow","springfield","shadow",-72.581,42.048,18,2048),
    ("shadow-amherst-residential","pioneer-valley","shadow",-72.512,42.365,18,2048),
    ("background-worcester-park","worcester","background",-71.848,42.261,19,1024),
    ("background-springfield-park","springfield","background",-72.57,42.072,19,1024),
    ("background-blue-hills","south-shore","background",-71.1,42.211,19,1024),
)
LARGE_SCENES={"transport-logan":8192,"industrial-devens":4096,"hospital-longwood":4096,"sports-gillette":4096}
