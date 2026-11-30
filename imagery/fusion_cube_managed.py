"""Snapshot managed imagery before the multimodal scientific job executes."""
from pathlib import Path
import json
import shutil
from tempfile import TemporaryDirectory

from .fusion_cube import CubeConfig, refs, build
from .trusted_sources import instant
from .remote_managed import result_path
from storage.snapshots import copy_verified


def validate(payload):
    config = CubeConfig.model_validate(payload)
    if any(r.path is not None for r in refs(config)):
        raise ValueError('Managed cube jobs accept opaque image IDs only.')
    approved = {}
    for ref in refs(config):
        uid = str(ref.image_id)
        if uid in approved and approved[uid] != ref.sha256:
            raise ValueError('Conflicting managed input hash approvals.')
        approved[uid] = ref.sha256
    return config


def run_managed(payload, job_id, progress, check):
    from .store import image_file, describe
    config = validate(payload)
    approved = {str(r.image_id): r.sha256 for r in refs(config)}
    paths = {uid: image_file(uid) for uid in approved}
    # Bind known source receipts to their physical roles. A catalog DSM
    # cannot become a DTM merely by changing the channel dropdown.
    for epoch in config.epochs:
        for role, channel in epoch.channels.items():
            raw=describe(str(channel.source.image_id)).get('provenance')
            try: receipt=json.loads(raw) if isinstance(raw,str) else {}
            except ValueError: receipt={}
            if not isinstance(receipt,dict):receipt={}
            if receipt.get('schema')=='geofathom-sentinel-acquisition-1':
                if channel.quantity!='reflectance' or role!=receipt['role'] or channel.source.band!=1 or channel.source.sha256!=receipt['source_sha256']:
                    raise ValueError('Optical channel differs from acquired source identity or band role.')
                if channel.datetime is None or instant(channel.datetime)!=instant(receipt['acquired_at']):
                    raise ValueError('Use the exact catalog optical observation timestamp.')
                calibration=receipt.get('catalog_calibration')
                if calibration and (channel.scale!=calibration['scale'] or channel.offset!=calibration['offset']):
                    raise ValueError('Optical calibration differs from acquired catalog metadata.')
                if channel.quality is None:
                    raise ValueError('Acquired optical observations require explicit native QA.')
            if receipt.get('schema')=='geofathom-trusted-acquisition-1':
                if channel.quantity!=receipt['quantity'] or channel.source.band!=1:
                    raise ValueError('Channel quantity differs from trusted acquisition receipt.')
                if receipt.get('vertical_datum') and channel.datum!=receipt['vertical_datum']:
                    raise ValueError('Channel datum differs from trusted acquisition receipt.')
                if channel.source.sha256!=receipt['source_sha256']:
                    raise ValueError('Trusted source byte identity differs from acquisition receipt.')
                if channel.quantity=='dsm' and channel.datetime is not None:
                    raise ValueError('Composite DSM publication time cannot be used as an observation epoch.')
                if channel.quantity=='gamma0':
                    if channel.datetime is None or instant(channel.datetime)!=instant(receipt['datetime']):
                        raise ValueError('Use the exact catalog radar observation timestamp.')
                    m=receipt['metadata']
                    if role!=receipt['role'] or channel.relative_orbit!=m['sat:relative_orbit'] or channel.orbit_state!=m['sat:orbit_state']:
                        raise ValueError('Radar geometry differs from acquisition receipt.')
            if receipt.get('schema')=='geofathom-lidar-cube-grid-1':
                if receipt['band_quantities'].get(str(channel.source.band))!=channel.quantity or channel.datum!=receipt['vertical_datum']:
                    raise ValueError('LiDAR channel role or datum differs from observed surface receipt.')
    size = sum(p.stat().st_size for p in paths.values())
    import rasterio
    with rasterio.open(paths[str(config.target.image_id)]) as target:
        output_bytes=target.width*target.height*8*(len(config.products)*(2*len(config.epochs)+3)+len(config.epochs))
    if size+output_bytes > config.disk_budget_mb*1024**2:
        raise ValueError('Input snapshots exceed the disk budget.')
    output = result_path(job_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < size+64*1024**2:
        raise ValueError('Insufficient snapshot disk space.')
    with TemporaryDirectory(prefix='fusion-input-'+str(job_id)+'-', dir=output.parent) as folder:
        mapping = {}
        for uid, source in paths.items():
            check()
            dest = Path(folder)/(uid+'.tif')
            if copy_verified(source, dest) != approved[uid]:
                raise ValueError('Managed source differs from approved bytes.')
            mapping[uid] = str(dest)
        data = config.model_dump(mode='json')
        def rewrite(obj):
            if isinstance(obj, dict):
                if obj.get('image_id'):
                    obj['path'] = mapping[obj['image_id']]
                    obj['image_id'] = None
                for value in obj.values():
                    rewrite(value)
            elif isinstance(obj, list):
                for value in obj:
                    rewrite(value)
        rewrite(data)
        try:
            receipt = build(data, output, progress, check)
            check()
        except BaseException:
            output.unlink(missing_ok=True)
            raise
        receipt['source_sha256'] = approved
        receipt['physical_recipe'] = config.model_dump(mode='json')
        return receipt
