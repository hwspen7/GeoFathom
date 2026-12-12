"""Opaque-ID calibration jobs with immutable project-compatible snapshots."""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from .fusion_calibration import CalibrationInput, refs, calibrate
from .remote_managed import result_path
from storage.snapshots import copy_verified


def validate(payload):
    c = CalibrationInput.model_validate(payload)
    if any(r.path is not None for r in refs(c)):
        raise ValueError('Managed calibration requires image IDs only.')
    return c


def run_managed(payload, job_id, progress, check):
    from .store import image_file

    c = validate(payload)
    expected = {str(r.image_id): r.sha256 for r in refs(c)}
    if len(expected) < 2:
        raise ValueError('Independent calibration inputs cannot alias.')
    paths = {uid: image_file(uid) for uid in expected}
    size = sum(p.stat().st_size for p in paths.values())
    out = result_path(job_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    if (
        size > 1024**3
        or shutil.disk_usage(out.parent).free < size + 128 * 1024**2
    ):
        raise ValueError('Calibration snapshot budget exceeded.')
    with TemporaryDirectory(
        prefix='calibration-input-' + str(job_id) + '-', dir=out.parent
    ) as folder:
        names = {}
        local = {}
        for uid, source in paths.items():
            check()
            path = Path(folder) / (uid + '.tif')
            if copy_verified(source, path) != expected[uid]:
                raise ValueError('Calibration source changed after approval.')
            local[uid] = str(path)
            names[str(path)] = uid
        data = c.model_dump(mode='json')
        for key in ['source', 'reference', 'controls']:
            data[key]['path'] = local[data[key].pop('image_id')]
        try:
            result = calibrate(data, out, progress, check, source_names=names)
            check()
            return result
        except BaseException:
            out.unlink(missing_ok=True)
            raise
