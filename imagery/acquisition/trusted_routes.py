"""Project-scoped trusted catalog discovery and durable asset ingestion."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Request
import httpx
from pydantic import Field
import rasterio

from .fusion_cube import Strict
from . import trusted_sources as sources
from .research_acquisition import client
from storage.database import StorageError

router = APIRouter(
    prefix='/projects/{project_id}/research/data/sources',
    tags=['research-data'],
)
Collection = Literal['cop-dem-glo-30', 'sentinel-1-rtc', '3dep-lidar-copc']


class Discovery(Strict):
    collection: Collection
    bbox: list[float] = Field(min_length=4, max_length=4)
    start: str | None = None
    end: str | None = None
    limit: int = Field(default=12, ge=1, le=12, strict=True)


class Selection(Strict):
    collection: Collection
    item: str = Field(min_length=1, max_length=250)
    role: Literal['data', 'vv', 'vh']


class Approval(Selection):
    manifest_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    byte_budget_mb: int = Field(default=128, ge=16, le=2048, strict=True)
    confirm_download: Literal[True]


def authorize(project, request, token):
    from intelligence.research_routes import _operator
    from storage.database import get_project

    _operator(request, token)
    get_project(project)


def failure(error):
    if isinstance(error, httpx.HTTPError):
        return HTTPException(
            502, 'Trusted source unavailable or transfer failed.'
        )
    from intelligence.research_routes import _fail

    return _fail(error)


@router.post('/discover')
def discover(
    project_id: str,
    body: Discovery,
    request: Request,
    token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token'),
):
    try:
        authorize(project_id, request, token)
        with client() as session:
            return sources.search(
                session,
                body.collection,
                body.bbox,
                body.start,
                body.end,
                body.limit,
            )
    except (
        StorageError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        httpx.HTTPError,
    ) as error:
        raise failure(error) from error


@router.post('/resolve')
def resolve(
    project_id: str,
    body: Selection,
    request: Request,
    token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token'),
):
    try:
        authorize(project_id, request, token)
        with client() as session:
            return sources.resolve(
                session, body.collection, body.item, body.role
            )
    except (
        StorageError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        httpx.HTTPError,
    ) as error:
        raise failure(error) from error


@router.post('/download', status_code=201)
def download(
    project_id: str,
    body: Approval,
    request: Request,
    token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token'),
):
    from .store import imagery_dir, store_upload

    try:
        authorize(project_id, request, token)
        if body.collection == '3dep-lidar-copc' and body.byte_budget_mb > 128:
            raise ValueError(
                'Managed LiDAR ingestion is limited to 128 MiB and ten million points.'
            )
        root = imagery_dir()
        root.mkdir(parents=True, exist_ok=True)
        if (
            shutil.disk_usage(root).free
            < body.byte_budget_mb * 1024**2 * 2 + 32 * 1024**2
        ):
            raise ValueError('Insufficient acquisition disk space.')
        with (
            client() as session,
            TemporaryDirectory(prefix='.trusted-acquire-', dir=root) as folder,
        ):
            approved = sources.resolve(
                session, body.collection, body.item, body.role
            )
            if approved['manifest_sha256'] != body.manifest_sha256:
                raise ValueError('Catalog manifest changed; resolve again.')
            cloud = approved['quantity'] == 'point_cloud'
            path = Path(folder) / ('raw.copc.laz' if cloud else 'raw.tif')
            receipt = sources.download(
                session, approved, path, body.byte_budget_mb
            )
            if cloud:
                from pyproj import CRS
                from intelligence.research_cloud import upload_stream
                from storage.database import _connect

                crs = CRS.from_user_input(receipt['native']['crs'])
                horizontal = next(
                    (c for c in crs.sub_crs_list if c.is_projected), crs
                )
                vertical = next(
                    (c for c in crs.sub_crs_list if c.is_vertical), None
                )
                epsg = horizontal.to_epsg()
                if (
                    epsg is None
                    or vertical is None
                    or any(
                        a.unit_conversion_factor != 1
                        for a in vertical.axis_info
                    )
                ):
                    raise ValueError(
                        'Cloud ingestion requires embedded metric horizontal CRS and explicit metric vertical datum.'
                    )
                with path.open('rb') as stream:
                    asset = upload_stream(
                        project_id,
                        stream,
                        body.item + '.copc.laz',
                        epsg,
                        vertical.name,
                    )
                with _connect() as conn:
                    conn.execute(
                        'CREATE TABLE IF NOT EXISTS research_cloud_acquisitions (cloud_id TEXT PRIMARY KEY REFERENCES research_clouds(id) ON DELETE CASCADE, receipt TEXT NOT NULL)'
                    )
                    conn.execute(
                        'INSERT INTO research_cloud_acquisitions VALUES (?,?)',
                        (
                            asset['id'],
                            json.dumps(
                                receipt, sort_keys=True, allow_nan=False
                            ),
                        ),
                    )
            else:
                asset = store_upload(
                    path,
                    body.item + '-' + body.role + '.tif',
                    provenance=json.dumps(
                        receipt, sort_keys=True, allow_nan=False
                    ),
                )
        return {
            'asset': asset,
            'asset_kind': 'cloud' if cloud else 'raster',
            'acquisition': receipt,
            'research_approval': False,
        }
    except (
        StorageError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        httpx.HTTPError,
        rasterio.errors.RasterioError,
    ) as error:
        raise failure(error) from error


class CloudGrid(Strict):
    cloud_id: str = Field(min_length=36, max_length=36)
    cloud_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    template_id: str = Field(min_length=36, max_length=36)
    template_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    minimum_returns: int = Field(default=3, ge=1, le=100, strict=True)


@router.post('/grid-cloud', status_code=201)
def grid_cloud(
    project_id: str,
    body: CloudGrid,
    request: Request,
    token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token'),
):
    from intelligence.research_cloud import snapshot
    from storage.snapshots import copy_verified
    from .store import image_file, imagery_dir, store_upload
    from .lidar_cube_grid import grid_cloud as execute

    try:
        authorize(project_id, request, token)
        root = imagery_dir()
        root.mkdir(parents=True, exist_ok=True)
        template = image_file(body.template_id)
        if (
            template.stat().st_size > 256 * 1024**2
            or shutil.disk_usage(root).free
            < template.stat().st_size + 128 * 1024**2
        ):
            raise ValueError('Insufficient cloud grid snapshot budget.')
        with (
            snapshot(project_id, body.cloud_id) as (cloud, stream),
            TemporaryDirectory(prefix='.cloud-grid-', dir=root) as folder,
        ):
            if cloud['sha256'] != body.cloud_sha256:
                raise ValueError('Point-cloud identity differs from approval.')
            local = Path(folder) / 'template.tif'
            if copy_verified(template, local) != body.template_sha256:
                raise ValueError('Template bytes differ from approval.')
            output = Path(folder) / 'observed-surfaces.tif'
            receipt = execute(
                stream,
                local,
                output,
                epsg=cloud['epsg'],
                datum=cloud['datum'],
                minimum_returns=body.minimum_returns,
            )
            receipt.update(
                cloud_id=body.cloud_id,
                source_sha256=cloud['sha256'],
                template_id=body.template_id,
            )
            asset = store_upload(
                output,
                'LiDAR observed ground and surface.tif',
                provenance=json.dumps(receipt, sort_keys=True, allow_nan=False),
            )
        return {'asset': asset, 'grid': receipt, 'research_approval': False}
    except (
        StorageError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        rasterio.errors.RasterioError,
    ) as error:
        raise failure(error) from error


class TargetGrid(Strict):
    bbox: list[float] = Field(min_length=4, max_length=4)
    resolution_m: float = Field(default=10, ge=2, le=1000)


@router.post('/target-grid', status_code=201)
def target_grid(
    project_id: str,
    body: TargetGrid,
    request: Request,
    token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token'),
):
    from .store import imagery_dir, store_upload
    from .fusion_target import create

    try:
        authorize(project_id, request, token)
        root = imagery_dir()
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.fusion-target-', dir=root) as folder:
            path = Path(folder) / 'target.tif'
            receipt = create(body.bbox, body.resolution_m, path)
            asset = store_upload(
                path,
                'Metric fusion analysis grid.tif',
                provenance=json.dumps(receipt, sort_keys=True, allow_nan=False),
            )
        return {'asset': asset, 'grid': receipt, 'research_approval': False}
    except (
        StorageError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        rasterio.errors.RasterioError,
    ) as error:
        raise failure(error) from error


from .fusion_region_plan import RegionalInput


@router.post('/regional/plan')
def regional_plan(
    project_id: str,
    body: RegionalInput,
    request: Request,
    token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token'),
):
    from .fusion_region_plan import plan

    try:
        authorize(project_id, request, token)
        with client() as session:
            return plan(session, body)
    except (
        StorageError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        httpx.HTTPError,
    ) as error:
        raise failure(error) from error


@router.post('/regional/{job_id}/register', status_code=201)
def register_region(
    project_id: str,
    job_id: str,
    request: Request,
    token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token'),
):
    from orchestration.queue import get_job
    from storage.database import _connect
    from .fusion_regional_managed import archive_path
    from .remote_windowed import digest
    from .store import imagery_dir, store_upload, describe, image_file
    import zipfile

    imported = []
    try:
        authorize(project_id, request, token)
        job = get_job(project_id, job_id)
        if (
            job['kind'] != 'regional_acquisition'
            or job['status'] != 'completed'
        ):
            raise ValueError(
                'Choose a completed regional acquisition from this project.'
            )
        path = archive_path(job_id)
        if not path.is_file() or digest(path) != job['result']['sha256']:
            raise ValueError('Regional preparation archive changed.')
        root = imagery_dir()
        root.mkdir(parents=True, exist_ok=True)
        with _connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute(
                'CREATE TABLE IF NOT EXISTS research_region_registrations (job_id TEXT PRIMARY KEY REFERENCES gis_jobs(id) ON DELETE CASCADE, result TEXT NOT NULL)'
            )
            old = conn.execute(
                'SELECT result FROM research_region_registrations WHERE job_id=?',
                (job_id,),
            ).fetchone()
            if old:
                result = json.loads(old['result'])
                for asset in result['assets']:
                    describe(asset['id'])
                return result
            products = [
                dict(path='target.tif', kind='target'),
                *job['result']['products'],
            ]
            if len(list(root.glob('*.tif'))) + len(products) > 100:
                raise ValueError(
                    'Regional assets exceed the current imagery catalog capacity.'
                )
            with (
                zipfile.ZipFile(path) as archive,
                TemporaryDirectory(
                    prefix='.register-region-', dir=root
                ) as folder,
            ):
                for i, product in enumerate(products):
                    name = product['path']
                    import re

                    if not re.fullmatch(r'[A-Za-z0-9_.-]+\.tif', name):
                        raise ValueError('Invalid regional raster member.')
                    info = archive.getinfo(name)
                    if not 0 < info.file_size <= 64 * 1024**2:
                        raise ValueError(
                            'Regional raster member exceeds the registration budget.'
                        )
                    target = Path(folder) / (str(i) + '.tif')
                    with (
                        archive.open(info) as source,
                        target.open('xb') as dest,
                    ):
                        count = 0
                        while block := source.read(1024**2):
                            count += len(block)
                            if count > info.file_size:
                                raise ValueError(
                                    'Regional raster member exceeds declared length.'
                                )
                            dest.write(block)
                    if count != info.file_size or (
                        product.get('sha256')
                        and digest(target) != product['sha256']
                    ):
                        raise ValueError(
                            'Regional raster identity differs from prepared evidence.'
                        )
                    receipt = dict(
                        schema='geofathom-regional-asset-1',
                        regional_job_id=job_id,
                        plan_sha256=job['result']['plan']['plan_sha256'],
                        source_product=product,
                        platform=job['result']['plan']['selected_platform'],
                    )
                    asset = store_upload(
                        target,
                        name,
                        provenance=json.dumps(
                            receipt, sort_keys=True, allow_nan=False
                        ),
                    )
                    imported.append(asset)
            result = {
                'assets': imported,
                'research_approval': False,
                'regional_job_id': job_id,
            }
            conn.execute(
                'INSERT INTO research_region_registrations VALUES (?,?)',
                (job_id, json.dumps(result)),
            )
        return result
    except (
        StorageError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        rasterio.errors.RasterioError,
        zipfile.BadZipFile,
    ) as error:
        for asset in imported:
            try:
                file = image_file(asset['id'])
                file.unlink(missing_ok=True)
                file.with_suffix('.json').unlink(missing_ok=True)
            except OSError:
                pass
        raise failure(error) from error


@router.get('/calibrations')
def calibration_models(
    project_id: str,
    request: Request,
    token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token'),
):
    from orchestration.queue import list_jobs, get_job

    try:
        authorize(project_id, request, token)
        models = []
        for row in list_jobs(project_id, 100):
            if (
                row['kind'] == 'fusion_calibrate'
                and row['status'] == 'completed'
            ):
                result = get_job(project_id, row['id'])['result']
                models.append(
                    dict(
                        id=row['id'],
                        unit=result['unit'],
                        datum=result['datum'],
                        check=result['model']['check'],
                        bias_model={
                            'model': result['model'],
                            'model_sha256': result['model_sha256'],
                        },
                    )
                )
        return {'models': models}
    except (StorageError, ValueError, TypeError, KeyError, OSError) as error:
        raise failure(error) from error


class ElevationSource(Strict):
    image_id: str = Field(min_length=36, max_length=36)
    image_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    band: int = Field(default=1, ge=1, le=64, strict=True)
    vertical_datum: str | None = Field(
        default=None, min_length=1, max_length=160
    )
    confirm_elevation_metres: Literal[True]


@router.post('/elevation-band', status_code=201)
def elevation_source(
    project_id: str,
    body: ElevationSource,
    request: Request,
    token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token'),
):
    from .research_elevation_source import extract

    try:
        authorize(project_id, request, token)
        return extract(
            body.image_id, body.image_sha256, body.band, body.vertical_datum
        )
    except (
        StorageError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        rasterio.errors.RasterioError,
    ) as error:
        raise failure(error) from error
