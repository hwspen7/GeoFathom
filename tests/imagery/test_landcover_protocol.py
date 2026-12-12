import copy
import hashlib
import pytest
from tooling.landcover_protocol import validate_partition
from tooling.fusion_natural_benchmark import ROOT


def manifest():
    m = {
        'protocol': {'train': ['a'], 'development': ['b'], 'test': ['c']},
        'regions': {},
        'members': {},
    }
    for r in 'abc':
        m['regions'][r] = {'tiles': [r + '.tif']}
        for kind in ('images', 'labels'):
            m['members'][ROOT + r + '/' + kind + '/' + r + '.tif'] = {
                'sha256': hashlib.sha256((r + kind).encode()).hexdigest()
            }
    return m


def test_model_partitions_reject_leakage_before_training():
    m = manifest()
    assert validate_partition(m) == m['protocol']
    for left, right in [
        ('train', 'development'),
        ('train', 'test'),
        ('development', 'test'),
    ]:
        bad = copy.deepcopy(m)
        bad['protocol'][right] = bad['protocol'][left]
        with pytest.raises(ValueError, match='distinct'):
            validate_partition(bad)
    bad = copy.deepcopy(m)
    bad['members'][ROOT + 'c/images/c.tif'] = bad['members'][
        ROOT + 'b/images/b.tif'
    ]
    with pytest.raises(ValueError, match='image bytes'):
        validate_partition(bad)
    bad = copy.deepcopy(m)
    bad['regions']['a']['tiles'] *= 2
    with pytest.raises(ValueError, match='unique'):
        validate_partition(bad)
    bad = copy.deepcopy(m)
    bad['protocol']['test'] = []
    with pytest.raises(ValueError, match='named'):
        validate_partition(bad)
