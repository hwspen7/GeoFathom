"""Preregister independent real-region research missions, never fake results.

US NAIP, 3DEP DTM and classified LAZ stay in their supported regions. Optical
and open-ocean tasks extend across continents. Availability is not assumed.
The fixed five-case regression manifest is never rewritten.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
import random
from pathlib import Path
from shapely.geometry import box, shape
from tooling.research_mission_blind import make_case
from tooling.research_live_replay import read_cases

# These pools are evaluator-only geography, not plan or result fixtures.
REGIONS = {
    "urban": [
        ("Seattle, Washington, USA", -122.332, 47.606),
        ("Portland, Oregon, USA", -122.676, 45.523),
        ("San Jose, California, USA", -121.886, 37.338),
        ("Sacramento, California, USA", -121.494, 38.582),
        ("San Diego, California, USA", -117.161, 32.716),
        ("Phoenix, Arizona, USA", -112.074, 33.448),
        ("Tucson, Arizona, USA", -110.975, 32.222),
        ("Las Vegas, Nevada, USA", -115.140, 36.170),
        ("Salt Lake City, Utah, USA", -111.891, 40.761),
        ("Denver, Colorado, USA", -104.990, 39.739),
        ("Albuquerque, New Mexico, USA", -106.650, 35.084),
        ("Austin, Texas, USA", -97.743, 30.267),
        ("Dallas, Texas, USA", -96.797, 32.777),
        ("Houston, Texas, USA", -95.370, 29.760),
        ("Minneapolis, Minnesota, USA", -93.265, 44.978),
        ("Milwaukee, Wisconsin, USA", -87.907, 43.039),
        ("Chicago, Illinois, USA", -87.630, 41.878),
        ("Indianapolis, Indiana, USA", -86.158, 39.768),
        ("Columbus, Ohio, USA", -83.000, 39.962),
        ("Cleveland, Ohio, USA", -81.694, 41.499),
        ("Pittsburgh, Pennsylvania, USA", -79.996, 40.441),
        ("Buffalo, New York, USA", -78.879, 42.886),
        ("Philadelphia, Pennsylvania, USA", -75.165, 39.953),
        ("Boston, Massachusetts, USA", -71.059, 42.360),
        ("Baltimore, Maryland, USA", -76.612, 39.290),
        ("Richmond, Virginia, USA", -77.436, 37.541),
        ("Raleigh, North Carolina, USA", -78.639, 35.780),
        ("Atlanta, Georgia, USA", -84.388, 33.749),
    ],
    "hydrology": [
        ("Bend, Oregon, USA", -121.315, 44.058),
        ("Medford, Oregon, USA", -122.875, 42.326),
        ("Redding, California, USA", -122.391, 40.587),
        ("Santa Rosa, California, USA", -122.714, 38.440),
        ("Reno, Nevada, USA", -119.813, 39.530),
        ("Boise, Idaho, USA", -116.202, 43.615),
        ("Missoula, Montana, USA", -114.000, 46.872),
        ("Helena, Montana, USA", -112.027, 46.589),
        ("Casper, Wyoming, USA", -106.313, 42.850),
        ("Rapid City, South Dakota, USA", -103.231, 44.080),
        ("Duluth, Minnesota, USA", -92.100, 46.787),
        ("La Crosse, Wisconsin, USA", -91.239, 43.813),
        ("Dubuque, Iowa, USA", -90.665, 42.501),
        ("Iowa City, Iowa, USA", -91.530, 41.661),
        ("Jefferson City, Missouri, USA", -92.174, 38.577),
        ("Fayetteville, Arkansas, USA", -94.157, 36.063),
        ("Chattanooga, Tennessee, USA", -85.309, 35.045),
        ("Knoxville, Tennessee, USA", -83.920, 35.961),
        ("Lexington, Kentucky, USA", -84.503, 38.041),
        ("Charleston, West Virginia, USA", -81.633, 38.350),
        ("Morgantown, West Virginia, USA", -79.956, 39.629),
        ("Burlington, Vermont, USA", -73.212, 44.476),
        ("Concord, New Hampshire, USA", -71.537, 43.208),
        ("Bangor, Maine, USA", -68.777, 44.801),
        ("Harrisburg, Pennsylvania, USA", -76.884, 40.273),
        ("Blacksburg, Virginia, USA", -80.414, 37.230),
        ("Greenville, South Carolina, USA", -82.394, 34.852),
        ("Athens, Georgia, USA", -83.378, 33.951),
    ],
    "optical": [
        ("Vancouver, Canada", -123.121, 49.283),
        ("Calgary, Canada", -114.071, 51.045),
        ("Montreal, Canada", -73.567, 45.502),
        ("Mexico City, Mexico", -99.133, 19.433),
        ("Bogota, Colombia", -74.072, 4.711),
        ("Quito, Ecuador", -78.468, -0.181),
        ("Lima, Peru", -77.042, -12.046),
        ("Santiago, Chile", -70.669, -33.449),
        ("Curitiba, Brazil", -49.273, -25.428),
        ("Cordoba, Argentina", -64.188, -31.420),
        ("Porto, Portugal", -8.610, 41.158),
        ("Valencia, Spain", -0.376, 39.470),
        ("Toulouse, France", 1.444, 43.604),
        ("Florence, Italy", 11.256, 43.770),
        ("Freiburg, Germany", 7.842, 47.999),
        ("Ljubljana, Slovenia", 14.506, 46.056),
        ("Cape Town, South Africa", 18.424, -33.925),
        ("Nairobi, Kenya", 36.821, -1.292),
        ("Kigali, Rwanda", 30.061, -1.944),
        ("Marrakesh, Morocco", -7.981, 31.630),
        ("Bengaluru, India", 77.594, 12.972),
        ("Chiang Mai, Thailand", 98.993, 18.788),
        ("Taipei, Taiwan", 121.565, 25.033),
        ("Sapporo, Japan", 141.354, 43.062),
        ("Perth, Australia", 115.861, -31.952),
        ("Adelaide, Australia", 138.601, -34.929),
        ("Christchurch, New Zealand", 172.636, -43.532),
        ("Canberra, Australia", 149.130, -35.281),
    ],
    "marine": [
        ("North Pacific near 160 W 35 N", -160, 35),
        ("North Pacific near 145 W 40 N", -145, 40),
        ("North Pacific near 135 W 25 N", -135, 25),
        ("North Pacific near 165 E 30 N", 165, 30),
        ("North Pacific near 155 E 20 N", 155, 20),
        ("Equatorial Pacific near 155 W", -155, 0),
        ("South Pacific near 145 W 25 S", -145, -25),
        ("South Pacific near 120 W 35 S", -120, -35),
        ("South Pacific near 160 W 40 S", -160, -40),
        ("South Pacific near 150 W 10 S", -150, -10),
        ("North Atlantic near 45 W 35 N", -45, 35),
        ("North Atlantic near 35 W 45 N", -35, 45),
        ("North Atlantic near 50 W 20 N", -50, 20),
        ("Atlantic near 30 W 15 N", -30, 15),
        ("Equatorial Atlantic near 25 W", -25, 0),
        ("South Atlantic near 20 W 30 S", -20, -30),
        ("South Atlantic near 10 W 40 S", -10, -40),
        ("South Atlantic near 5 E 25 S", 5, -25),
        ("Indian Ocean near 70 E 20 S", 70, -20),
        ("Indian Ocean near 90 E 30 S", 90, -30),
        ("Indian Ocean near 80 E 45 S", 80, -45),
        ("Indian Ocean near 55 E 15 S", 55, -15),
        ("Indian Ocean near 85 E 5 S", 85, -5),
        ("Arabian Sea near 65 E 15 N", 65, 15),
        ("Bay of Bengal near 88 E 12 N", 88, 12),
        ("Southern Pacific near 100 W 50 S", -100, -50),
        ("Southern Atlantic near 25 W 50 S", -25, -50),
        ("Indian Ocean near 100 E 20 S", 100, -20),
    ],
    "lidar": [
        ("Eugene, Oregon, USA", -123.086, 44.052),
        ("Salem, Oregon, USA", -123.035, 44.943),
        ("Olympia, Washington, USA", -122.900, 47.037),
        ("Bellingham, Washington, USA", -122.478, 48.752),
        ("Spokane, Washington, USA", -117.426, 47.658),
        ("Yakima, Washington, USA", -120.506, 46.602),
        ("Santa Barbara, California, USA", -119.698, 34.421),
        ("Santa Cruz, California, USA", -122.031, 36.974),
        ("Fresno, California, USA", -119.787, 36.738),
        ("Durango, Colorado, USA", -107.881, 37.276),
        ("Colorado Springs, Colorado, USA", -104.822, 38.834),
        ("Pueblo, Colorado, USA", -104.609, 38.254),
        ("Ogden, Utah, USA", -111.974, 41.223),
        ("Logan, Utah, USA", -111.834, 41.737),
        ("Lawrence, Kansas, USA", -95.235, 38.971),
        ("Manhattan, Kansas, USA", -96.571, 39.183),
        ("Lincoln, Nebraska, USA", -96.685, 40.814),
        ("Omaha, Nebraska, USA", -95.938, 41.257),
        ("Bloomington, Indiana, USA", -86.526, 39.165),
        ("Ann Arbor, Michigan, USA", -83.744, 42.281),
        ("Grand Rapids, Michigan, USA", -85.668, 42.963),
        ("Akron, Ohio, USA", -81.519, 41.082),
        ("Dayton, Ohio, USA", -84.192, 39.759),
        ("State College, Pennsylvania, USA", -77.861, 40.793),
        ("Ithaca, New York, USA", -76.501, 42.444),
        ("Syracuse, New York, USA", -76.148, 43.048),
        ("Worcester, Massachusetts, USA", -71.802, 42.263),
        ("Providence, Rhode Island, USA", -71.413, 41.824),
    ],
}


def generate(count, seed, previous=(), aerial_year=2024, lidar_year=2020):
    if count not in (25, 50, 100):
        raise ValueError("Use a 25, 50 or 100 mission cohort.")
    if not 2010 <= aerial_year <= 2026 or not 2000 <= lidar_year <= 2026:
        raise ValueError("Use explicit historical source years.")
    rng = random.Random(seed)
    seen = list(previous)
    cases = []
    for family, pool in REGIONS.items():
        choices = list(pool)
        rng.shuffle(choices)
        accepted = 0
        for site in choices:
            _, lon, lat = site
            radius = 1.6 if family == "marine" else 0.08
            footprint = box(
                lon - radius, lat - radius, lon + radius, lat + radius
            )
            if any(footprint.intersects(g) for g in seen):
                continue
            row = make_case(family, site)
            if family == "urban":
                row["question"] = row["question"].replace(
                    "acquired in 2023", f"acquired in {aerial_year}"
                )
                row["source_options"].update(
                    aerial_start=f"{aerial_year}-01-01",
                    aerial_end=f"{aerial_year}-12-31",
                )
            if family == "lidar":
                row["question"] = row["question"].replace(
                    "acquired in 2020", f"acquired in {lidar_year}"
                )
                row["source_options"].update(
                    lidar_start=f"{lidar_year}-01-01",
                    lidar_end=f"{lidar_year}-12-31",
                )
            cases.append(row)
            seen.append(footprint)
            accepted += 1
            if accepted == count // 5:
                break
        if accepted != count // 5:
            raise ValueError(
                "Insufficient disjoint evaluation geography for " + family
            )
    rng.shuffle(cases)
    return {
        "seed": seed,
        "cases": cases,
        "scope": "Preregistered real-region campaign; actual source availability and accuracy are not assumed.",
        "source_years": {"aerial": aerial_year, "lidar": lidar_year},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, choices=(25, 50, 100), default=25)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--aerial-year", type=int, default=2024)
    p.add_argument("--lidar-year", type=int, default=2020)
    p.add_argument("--previous-campaign", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    previous = [
        shape(r["report"]["context"]["area"])
        for r in read_cases(a.previous_campaign)
    ]
    result = generate(a.count, a.seed, previous, a.aerial_year, a.lidar_year)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"PREREGISTERED {len(result['cases'])} missions: {a.output}")
    print("No live execution or source availability is certified.")


if __name__ == "__main__":
    main()
