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

router = APIRouter(prefix='/projects/{project_id}/research/data/sources', tags=['research-data'])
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
        return HTTPException(502, 'Trusted source unavailable or transfer failed.')
    from intelligence.research_routes import _fail
    return _fail(error)


@router.post('/discover')
def discover(project_id: str, body: Discovery, request: Request,
             token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token')):
    try:
        authorize(project_id, request, token)
        with client() as session:
            return sources.search(session, body.collection, body.bbox, body.start, body.end, body.limit)
    except (StorageError, ValueError, TypeError, KeyError, OSError, httpx.HTTPError) as error:
        raise failure(error) from error


@router.post('/resolve')
def resolve(project_id: str, body: Selection, request: Request,
            token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token')):
    try:
        authorize(project_id, request, token)
        with client() as session:
            return sources.resolve(session, body.collection, body.item, body.role)
    except (StorageError, ValueError, TypeError, KeyError, OSError, httpx.HTTPError) as error:
        raise failure(error) from error


@router.post('/download', status_code=201)
def download(project_id: str, body: Approval, request: Request,
             token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token')):
    from .store import imagery_dir, store_upload
    try:
        authorize(project_id, request, token)
        if body.collection == '3dep-lidar-copc' and body.byte_budget_mb > 128:
            raise ValueError('Managed LiDAR ingestion is limited to 128 MiB and ten million points.')
        root = imagery_dir()
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < body.byte_budget_mb*1024**2*2+32*1024**2:
            raise ValueError('Insufficient acquisition disk space.')
        with client() as session, TemporaryDirectory(prefix='.trusted-acquire-', dir=root) as folder:
            approved = sources.resolve(session, body.collection, body.item, body.role)
            if approved['manifest_sha256'] != body.manifest_sha256:
                raise ValueError('Catalog manifest changed; resolve again.')
            cloud = approved['quantity'] == 'point_cloud'
            path = Path(folder)/('raw.copc.laz' if cloud else 'raw.tif')
            receipt = sources.download(session, approved, path, body.byte_budget_mb)
            if cloud:
                from pyproj import CRS
                from intelligence.research_cloud import upload_stream
                from storage.database import _connect
                crs = CRS.from_user_input(receipt['native']['crs'])
                horizontal = next((c for c in crs.sub_crs_list if c.is_projected), crs)
                vertical = next((c for c in crs.sub_crs_list if c.is_vertical), None)
                epsg = horizontal.to_epsg()
                if epsg is None or vertical is None or any(a.unit_conversion_factor != 1 for a in vertical.axis_info):
                    raise ValueError('Cloud ingestion requires embedded metric horizontal CRS and explicit metric vertical datum.')
                with path.open('rb') as stream:
                    asset = upload_stream(project_id, stream, body.item+'.copc.laz', epsg, vertical.name)
                with _connect() as conn:
                    conn.execute('CREATE TABLE IF NOT EXISTS research_cloud_acquisitions (cloud_id TEXT PRIMARY KEY REFERENCES research_clouds(id) ON DELETE CASCADE, receipt TEXT NOT NULL)')
                    conn.execute('INSERT INTO research_cloud_acquisitions VALUES (?,?)', (asset['id'], json.dumps(receipt, sort_keys=True, allow_nan=False)))
            else:
                asset = store_upload(path, body.item+'-'+body.role+'.tif', provenance=json.dumps(receipt, sort_keys=True, allow_nan=False))
        return {'asset': asset, 'asset_kind': 'cloud' if cloud else 'raster', 'acquisition': receipt, 'research_approval': False}
    except (StorageError, ValueError, TypeError, KeyError, OSError, RuntimeError, httpx.HTTPError, rasterio.errors.RasterioError) as error:
        raise failure(error) from error


class CloudGrid(Strict):
    cloud_id: str = Field(min_length=36, max_length=36)
    cloud_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    template_id: str = Field(min_length=36, max_length=36)
    template_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    minimum_returns: int = Field(default=3, ge=1, le=100, strict=True)


@router.post('/grid-cloud', status_code=201)
def grid_cloud(project_id: str, body: CloudGrid, request: Request,
               token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token')):
    from intelligence.research_cloud import snapshot
    from storage.snapshots import copy_verified
    from .store import image_file, imagery_dir, store_upload
    from .lidar_cube_grid import grid_cloud as execute
    try:
        authorize(project_id, request, token)
        root=imagery_dir();root.mkdir(parents=True,exist_ok=True)
        template=image_file(body.template_id)
        if template.stat().st_size>256*1024**2 or shutil.disk_usage(root).free<template.stat().st_size+128*1024**2:
            raise ValueError('Insufficient cloud grid snapshot budget.')
        with snapshot(project_id,body.cloud_id) as (cloud,stream),TemporaryDirectory(prefix='.cloud-grid-',dir=root) as folder:
            if cloud['sha256']!=body.cloud_sha256:raise ValueError('Point-cloud identity differs from approval.')
            local=Path(folder)/'template.tif'
            if copy_verified(template,local)!=body.template_sha256:raise ValueError('Template bytes differ from approval.')
            output=Path(folder)/'observed-surfaces.tif'
            receipt=execute(stream,local,output,epsg=cloud['epsg'],datum=cloud['datum'],minimum_returns=body.minimum_returns)
            receipt.update(cloud_id=body.cloud_id,source_sha256=cloud['sha256'],template_id=body.template_id)
            asset=store_upload(output,'LiDAR observed ground and surface.tif',provenance=json.dumps(receipt,sort_keys=True,allow_nan=False))
        return {'asset':asset,'grid':receipt,'research_approval':False}
    except (StorageError, ValueError, TypeError, KeyError, OSError, RuntimeError, rasterio.errors.RasterioError) as error:
        raise failure(error) from error


class TargetGrid(Strict):
    bbox: list[float] = Field(min_length=4, max_length=4)
    resolution_m: float = Field(default=10, ge=2, le=1000)


@router.post('/target-grid', status_code=201)
def target_grid(project_id: str, body: TargetGrid, request: Request,
                token: str | None = Header(default=None, alias='X-GeoFathom-Admin-Token')):
    from .store import imagery_dir, store_upload
    from .fusion_target import create
    try:
        authorize(project_id,request,token)
        root=imagery_dir();root.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(prefix='.fusion-target-',dir=root) as folder:
            path=Path(folder)/'target.tif'
            receipt=create(body.bbox,body.resolution_m,path)
            asset=store_upload(path,'Metric fusion analysis grid.tif',provenance=json.dumps(receipt,sort_keys=True,allow_nan=False))
        return {'asset':asset,'grid':receipt,'research_approval':False}
    except (StorageError, ValueError, TypeError, KeyError, OSError, RuntimeError, rasterio.errors.RasterioError) as error:
        raise failure(error) from error
