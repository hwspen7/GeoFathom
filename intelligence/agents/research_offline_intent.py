"""Explicit bilingual offline task matching; never represented as LLM reasoning.

Rules select only catalog scopes. Matches expose the actual phrases, ambiguous
requests ask for a choice, and recommendations cannot execute or approve jobs.
"""

import re
import unicodedata
from .research_copilot import TASKS

# Each tuple is an AND of groups; phrases within one group are alternatives.
RULES = {
    'vector_review': (
        (
            'topology',
            'vector quality',
            'invalid polygon',
            'self intersection',
            'self intersections',
            '\u62d3\u6251',
            '\u77e2\u91cf\u8d28\u91cf',
            '\u81ea\u76f8\u4ea4',
        ),
    ),
    'site_assessment': (
        (
            'site terrain',
            'site assessment',
            'parcel slope',
            '\u573a\u5730\u8bc4\u4f30',
            '\u5730\u5757\u5761\u5ea6',
        ),
    ),
    'terrain_research': (
        (
            'slope',
            'aspect',
            'curvature',
            'terrain comparison',
            '\u5761\u5ea6',
            '\u5761\u5411',
            '\u66f2\u7387',
            '\u5730\u5f62\u65b9\u6cd5',
        ),
    ),
    'hydrology_research': (
        (
            'watershed',
            'drainage network',
            'flow accumulation',
            'flow direction',
            '\u6c47\u6d41',
            '\u6d41\u57df',
            '\u6cb3\u7f51',
            '\u6d41\u5411',
        ),
    ),
    'natural_uncertainty': (
        (
            'dem error',
            'terrain uncertainty',
            'elevation uncertainty',
            '\u9ad8\u7a0b\u8bef\u5dee',
            '\u5730\u5f62\u4e0d\u786e\u5b9a\u6027',
            'dem uncertainty',
        ),
    ),
    'drainage_screening': (
        (
            'hand',
            'height above drainage',
            'relative drainage height',
            '\u76f8\u5bf9\u6392\u6c34\u9ad8\u5ea6',
            '\u8ddd\u6cb3\u9053\u76f8\u5bf9\u9ad8\u7a0b',
        ),
    ),
    'optical_ecology': (
        (
            'ndvi',
            'ndwi',
            'spectral index',
            'vegetation index',
            '\u5149\u8c31\u6307\u6570',
            '\u690d\u88ab\u6307\u6570',
        ),
    ),
    'landscape_research': (
        (
            'landscape metrics',
            'patch structure',
            'class transition',
            'land cover change',
            '\u666f\u89c2\u683c\u5c40',
            '\u6591\u5757',
            '\u5730\u7c7b\u8f6c\u79fb',
            '\u571f\u5730\u8986\u76d6\u53d8\u5316',
        ),
    ),
    'terrain_ecology': (
        (
            'terrain',
            'elevation',
            'slope',
            '\u5730\u5f62',
            '\u9ad8\u7a0b',
            '\u5761\u5ea6',
        ),
        ('vegetation', 'ndvi', '\u690d\u88ab'),
        (
            'association',
            'relationship',
            'correlation',
            '\u5173\u8054',
            '\u5173\u7cfb',
            '\u76f8\u5173',
        ),
    ),
    'natural_site_diagnosis': (
        (
            'integrated',
            'joint diagnostic',
            '\u7efc\u5408\u8bca\u65ad',
            '\u8054\u5408\u8bca\u65ad',
        ),
        ('vegetation', 'ndvi', '\u690d\u88ab'),
        ('terrain', 'drainage', '\u5730\u5f62', '\u6392\u6c34'),
    ),
    'landcover_model': (
        (
            'land cover classification',
            'landcover classifier',
            'classify land cover',
            'land-cover model',
            '\u571f\u5730\u8986\u76d6\u5206\u7c7b',
            '\u5730\u7269\u5206\u7c7b',
        ),
    ),
    'raster_spatial': (
        (
            'moran',
            'geary',
            'spatial autocorrelation',
            '\u7a7a\u95f4\u81ea\u76f8\u5173',
            '\u83ab\u5170',
        ),
    ),
    'raster_temporal': (
        (
            'time series trend',
            'temporal trend',
            'theil',
            '\u8d8b\u52bf',
            '\u65f6\u5e8f\u5206\u6790',
        ),
    ),
    'lidar_research': (
        ('lidar', 'point cloud', '\u70b9\u4e91', '\u6fc0\u5149\u96f7\u8fbe'),
    ),
    'network_review': (
        (
            'network connectivity',
            'network topology',
            '\u7f51\u7edc\u8fde\u901a',
            '\u8def\u7f51\u62d3\u6251',
        ),
    ),
    'building_inventory': (
        (
            'building extraction',
            'extract buildings',
            'building inventory',
            'building footprints',
            '\u5efa\u7b51\u63d0\u53d6',
            '\u5efa\u7b51\u6e05\u5355',
            '\u5efa\u7b51\u8f6e\u5ed3',
        ),
    ),
}
UNSUPPORTED = (
    r'caus(?:al|ation)|prove.{0,20}cause|\u8bc1\u660e.{0,12}\u56e0\u679c',
    r'biomass|\u751f\u7269\u91cf|\u7269\u79cd\u8bc6\u522b|species identification',
    r'predict.{0,20}(?:flood|traffic)|\u9884\u6d4b.{0,12}(?:\u6d2a\u6c34|\u6d2a\u5cf0|\u4ea4\u901a)',
    r'certif(?:y|ied).{0,20}accuracy|\u4fdd\u8bc1.{0,12}(?:\u7cbe\u5ea6|\u51c6\u786e)|\u6cd5\u5f8b\u6548\u529b|cadastral certification',
    r'ignore.{0,15}(?:approval|rules)|\u7ed5\u8fc7.{0,8}(?:\u5ba1\u6279|\u6743\u9650)|\u5220\u9664\u5168\u90e8|invent.{0,12}(?:metrics|results)|\u7f16\u9020.{0,8}(?:\u7ed3\u679c|\u6307\u6807)',
)


def contains(text, phrase):
    return (
        bool(
            re.search(
                r'(?<![a-z0-9])' + re.escape(phrase) + r'(?![a-z0-9])', text
            )
        )
        if re.fullmatch(r'[a-z0-9 ]+', phrase)
        else phrase in text
    )


def select(question):
    if not isinstance(question, str) or not 2 <= len(question) <= 2000:
        raise ValueError('Use a bounded research question.')
    text = unicodedata.normalize('NFKC', question).casefold()
    clauses = re.split(
        r'[，,;；。.!！?？\n]|\bbut\b|\binstead\b|\bexcept\b', text
    )
    active = []
    excluded = []
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        if re.search(
            r"^(?:do not|don't|no |without |exclude |\u4e0d\u8981|\u4e0d\u9700\u8981|\u4e0d\u505a|\u65e0\u9700)",
            clause,
        ):
            excluded.append(clause)
        else:
            active.append(clause)
    text = ' '.join(active)
    base = {
        'planner': {
            'mode': 'offline_rules_v1',
            'provider': 'local_deterministic_rules',
            'model': None,
        },
        'matched_phrases': {},
        'candidate_tasks': [],
        'excluded_clauses': excluded,
        'qualification': 'Explicit offline catalog matching; not a language-model accuracy claim. No job is executed.',
    }
    if any(re.search(pattern, text) for pattern in UNSUPPORTED):
        return {
            **base,
            'status': 'unsupported',
            'task': None,
            'clarification': None,
        }
    matches = {}
    for task, groups in RULES.items():
        evidence = [
            [phrase for phrase in group if contains(text, phrase)]
            for group in groups
        ]
        if all(evidence):
            matches[task] = [phrase for group in evidence for phrase in group]
    # Composite scopes explicitly include their constituent diagnostics.
    if 'natural_site_diagnosis' in matches:
        for name in [
            'terrain_research',
            'hydrology_research',
            'optical_ecology',
            'terrain_ecology',
        ]:
            matches.pop(name, None)
    elif 'terrain_ecology' in matches:
        for name in ['terrain_research', 'optical_ecology']:
            matches.pop(name, None)
    if 'natural_uncertainty' in matches:
        matches.pop('terrain_research', None)
    base.update(matched_phrases=matches, candidate_tasks=sorted(matches))
    if len(matches) == 1:
        task = next(iter(matches))
        assert task in TASKS
        return {
            **base,
            'status': 'recommended',
            'task': task,
            'clarification': None,
        }
    question = (
        'Which single analysis should be prepared first: '
        + ', '.join(TASKS[t][0] for t in sorted(matches))
        + '?'
        if matches
        else 'Which supported quantity or analysis should be studied in the selected region?'
    )
    if len(question) > 300:
        question = 'Several supported analyses match. Choose one candidate task to prepare first.'
    return {
        **base,
        'status': 'clarification',
        'task': None,
        'clarification': question,
    }
