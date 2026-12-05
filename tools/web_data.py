# -*- coding: utf-8 -*-
"""
Data from the web: tile basemaps and map/feature services (used by
add_layer_to_qgis), satellite imagery and elevation from STAC catalogs, and
administrative boundaries.

Each is a thin wrapper around what QGIS and GDAL already do: QGIS's saved XYZ
tile connections, QGIS's layer detection for WMS/WMTS/WFS/OGC API services,
GDAL's streaming of cloud-optimized GeoTIFFs. The model picks the service,
collection or layer; when it doesn't know, the tools list what is available.
"""
import os
import re
from typing import Dict, List, Optional
from urllib.parse import quote

from langchain_core.tools import tool
from qgis.core import (
    QgsDataSourceUri,
    QgsProcessingUtils,
    QgsProject,
    QgsProviderRegistry,
    QgsProviderSublayerDetails,
    QgsRasterLayer,
    QgsSettings,
)

from ..logger.processing_logger import get_processing_logger
from ..utils.cancellation import RunCancelled
from ..utils.http import RequestError, fetch, fetch_json
from ..utils.layer_loading import add_to_project, layers_from_source
from ..utils.layer_matching import find_best_layer_match
from ..utils.map_view import map_view_lonlat

_logger = get_processing_logger()

# Earth Search: public STAC catalog of AWS open data (no account needed)
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen"


# ─────────────────────────────────────────────────────────────────────────────
# Tile basemaps (XYZ), for add_layer_to_qgis
# ─────────────────────────────────────────────────────────────────────────────
def xyz_connections() -> Dict[str, Dict[str, str]]:
    """The XYZ tile connections saved in QGIS (Browser ▸ XYZ Tiles)."""
    settings = QgsSettings()
    names: List[str] = []
    prefix = ""
    try:
        from qgis.core import QgsSettingsTree  # QGIS 3.30+

        node = QgsSettingsTree.node("connections")
        xyz = node.childNode("xyz") if node is not None else None
        if xyz is not None:
            names = list(xyz.items())
            prefix = "connections/xyz/items/{}/"
    except ImportError:
        names = []
    if not names:  # older QGIS
        settings.beginGroup("qgis/connections-xyz")
        names = list(settings.childGroups())
        settings.endGroup()
        prefix = "qgis/connections-xyz/{}/"
    connections = {}
    for name in names:
        key = prefix.format(name)
        if str(settings.value(key + "hidden", "false")).lower() == "true":
            continue
        connections[name] = {
            field: str(settings.value(key + field, "") or "")
            for field in ("url", "zmin", "zmax", "interpretation", "tile-pixel-ratio")
        }
    return {name: c for name, c in connections.items() if c["url"]}


def _xyz_uri(url: str, zmin: str = "", zmax: str = "", interpretation: str = "", pixel_ratio: str = "") -> str:
    """A QGIS XYZ layer source, as QGIS's own XYZ connections build it."""
    uri = QgsDataSourceUri()
    uri.setParam("type", "xyz")
    uri.setParam("url", url)
    if zmin not in ("", "-1"):
        uri.setParam("zmin", zmin)
    if zmax not in ("", "-1"):
        uri.setParam("zmax", zmax)
    if interpretation:
        uri.setParam("interpretation", interpretation)
    if pixel_ratio not in ("", "0"):
        uri.setParam("tilePixelRatio", pixel_ratio)
    return bytes(uri.encodedUri()).decode("utf-8")


def add_tiles(source: str, layer_name: Optional[str] = None) -> Optional[str]:
    """Add a tile basemap below the other layers; None if *source* isn't one.

    *source* is an XYZ URL template ({z}/{x}/{y}) or the name of a saved XYZ
    connection (only tried for names that aren't files or URLs).
    """
    text = source.strip()
    if re.search(r"\{[zxyq]\}", text, re.I):
        uri, name = _xyz_uri(text), layer_name or "Basemap"
    elif "://" not in text and not os.path.splitext(text)[1] and not os.path.exists(text):
        connections = xyz_connections()
        match = find_best_layer_match(text, list(connections))
        if not match:
            return None
        c = connections[match]
        uri = _xyz_uri(c["url"], c["zmin"], c["zmax"], c["interpretation"], c["tile-pixel-ratio"])
        name = layer_name or match
    else:
        return None
    layer = QgsRasterLayer(uri, name, "wms")
    if not layer.isValid():
        return f"**Error:** QGIS could not open the tiles of **{name}**."
    add_to_project([layer], at_bottom=True)
    return f"**Success:** Added the basemap **{layer.name()}** below the other layers."


# ─────────────────────────────────────────────────────────────────────────────
# Web map and feature services, for add_layer_to_qgis
# ─────────────────────────────────────────────────────────────────────────────
# Service type -> GDAL connection prefix (GDAL reads the service's
# capabilities and QGIS lists its layers, as its Data Source Manager does)
SERVICE_PREFIXES = {"WMS": "WMS:", "WMTS": "WMTS:", "WFS": "WFS:", "OGC API Features": "OAPIF:"}


def add_service_layer(url: str, service: str, service_layer: str = "", layer_name: Optional[str] = None) -> str:
    """Add one layer of a web service, or list its layers when none is named."""
    prefix = next(
        (p for s, p in SERVICE_PREFIXES.items() if s.lower() == (service or "").strip().lower()), None
    )
    if prefix is None:
        return f"**Error:** Unknown service **{service}**. Use one of: {', '.join(SERVICE_PREFIXES)}."
    source = url if url.upper().startswith(prefix) else prefix + url
    sublayers = QgsProviderRegistry.instance().querySublayers(source)
    if not sublayers:
        return f"**Error:** Could not read the layers of the {service} service at **{url}**."
    if not service_layer:
        lines = [
            f"- {d.name()}" + (f" — {d.description()}" if d.description() else "")
            for d in sublayers[:50]
        ]
        more = f"\n... and {len(sublayers) - 50} more" if len(sublayers) > 50 else ""
        return (
            f"The {service} service has {len(sublayers)} layer(s). Call add_layer_to_qgis again "
            "with service_layer set to one of:\n" + "\n".join(lines) + more
        )
    wanted = service_layer.strip()
    chosen = next((d for d in sublayers if d.name().lower() == wanted.lower()), None)
    if chosen is None:
        labels = {f"{d.name()} {d.description()}": d for d in sublayers}
        match = find_best_layer_match(wanted, list(labels))
        chosen = labels.get(match) if match else None
    if chosen is None:
        names = ", ".join(d.name() for d in sublayers[:30])
        return f"**Error:** The service has no layer **{service_layer}**. Its layers: {names}"
    options = QgsProviderSublayerDetails.LayerOptions(QgsProject.instance().transformContext())
    layer = chosen.toLayer(options)
    if layer is None or not layer.isValid():
        return f"**Error:** QGIS could not open the layer **{chosen.name()}**."
    # Map services describe their layers by title; feature services by name
    title = chosen.description() if prefix in ("WMS:", "WMTS:") and chosen.description() else chosen.name()
    layer.setName(layer_name or title)
    add_to_project([layer])
    return f"**Success:** Added **{layer.name()}** from the {service} service."


# ─────────────────────────────────────────────────────────────────────────────
# Satellite imagery and elevation (STAC catalogs)
# ─────────────────────────────────────────────────────────────────────────────
def _bbox(bbox: str):
    """[west, south, east, north] from 'w,s,e,n', or the current map view."""
    if bbox:
        values = [float(v) for v in re.split(r"[,\s]+", bbox.strip()) if v]
        if len(values) != 4:
            raise ValueError("bbox must be 'west,south,east,north' in degrees")
        return values
    view = map_view_lonlat()
    if view is None:
        raise ValueError("no map view to search in; give a bbox")
    return list(view)


def _raster_assets(assets: dict) -> List[str]:
    """Asset names that are images (GeoTIFF / COG)."""
    names = []
    for key, asset in assets.items():
        kind = str(asset.get("type", "")).lower()
        href = str(asset.get("href", "")).lower()
        if "tiff" in kind or href.endswith((".tif", ".tiff")):
            names.append(key)
    return names


def _gdal_path(href: str) -> str:
    """A GDAL path that streams *href* (no download of the whole file)."""
    match = re.match(r"s3://([^/]+)/(.+)", href)
    if match:  # public AWS bucket
        href = f"https://{match.group(1)}.s3.amazonaws.com/{match.group(2)}"
    if href.startswith(("http://", "https://")):
        return "/vsicurl?list_dir=no&url=" + quote(href, safe="")
    return href


def _mosaic(paths: List[str], name: str) -> Optional[str]:
    """A virtual raster (VRT) joining *paths*, or None if they don't share a CRS."""
    from osgeo import gdal, osr

    crs = set()
    for path in paths:
        dataset = gdal.Open(path)
        if dataset is None:
            return None
        reference = osr.SpatialReference(wkt=dataset.GetProjection())
        crs.add(reference.ExportToProj4())
    if len(crs) != 1:
        return None
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "mosaic"
    target = os.path.join(QgsProcessingUtils.tempFolder(), f"{slug}.vrt")
    vrt = gdal.BuildVRT(target, paths)
    if vrt is None:
        return None
    vrt = None  # noqa: F841 -- closing writes the file
    return target


def _item_lines(items: list) -> List[str]:
    lines = []
    for item in items:
        props = item.get("properties", {})
        cloud = props.get("eo:cloud_cover")
        cloud_text = f" | cloud {cloud:.0f}%" if isinstance(cloud, (int, float)) else ""
        assets = ", ".join(_raster_assets(item.get("assets", {}))[:15])
        lines.append(f"- {item.get('id')} | {str(props.get('datetime', ''))[:10]}{cloud_text} | assets: {assets}")
    return lines


@tool
def add_stac_data(
    collection: str = "",
    asset: str = "",
    item_ids: Optional[List[str]] = None,
    start_date: str = "",
    end_date: str = "",
    max_cloud_cover: Optional[float] = None,
    max_items: int = 1,
    bbox: str = "",
    catalog_url: str = EARTH_SEARCH,
) -> str:
    """
    Satellite imagery or elevation data from a STAC catalog, for the current
    map view (or a bbox), newest first. The default catalog, Earth Search
    (free AWS open data), has e.g. 'sentinel-2-l2a' (Sentinel-2, 10 m;
    asset 'visual' is true colour), 'landsat-c2-l2' (Landsat) and
    'cop-dem-glo-30' (Copernicus DEM 30 m, asset 'data'). Without a
    collection, lists the catalog's collections; without an asset, lists
    the matching items and their assets. With an asset, adds it: the data
    streams from the web, and several items are joined into one layer when
    they share a coordinate system.

    Args:
        collection: Collection id, e.g. 'sentinel-2-l2a'.
        asset: Asset to add, e.g. 'visual'; empty to list the items first.
        item_ids: Add these items (ids from a listing) instead of the newest.
        start_date: Earliest date, 'YYYY-MM-DD'.
        end_date: Latest date, 'YYYY-MM-DD'.
        max_cloud_cover: Maximum cloud cover in percent (optical imagery).
        max_items: How many items to add, newest first; more (e.g. 10) for
            tiled data such as a DEM covering a large area.
        bbox: 'west,south,east,north' in degrees; default the current map view.
        catalog_url: Another STAC API's URL.
    """
    catalog = catalog_url.rstrip("/")
    _logger.info(f"STAC {catalog}: {collection or '(collections)'} {asset or '(list)'}")
    try:
        if not collection:
            data = fetch_json(f"{catalog}/collections")
            lines = [
                f"- {c.get('id')}: {c.get('title') or c.get('description', '')[:80]}"
                for c in data.get("collections", [])
            ]
            return "Collections of the catalog:\n" + "\n".join(lines[:80])
        body = {
            "collections": [collection],
            "bbox": _bbox(bbox),
            "limit": max(1, min(int(max_items) if asset else 5, 20)),
            "sortby": [{"field": "properties.datetime", "direction": "desc"}],
        }
        if item_ids:
            body["ids"] = list(item_ids)[:20]
            body["limit"] = len(body["ids"])
        if start_date or end_date:
            start = f"{start_date}T00:00:00Z" if start_date else ".."
            end = f"{end_date}T23:59:59Z" if end_date else ".."
            body["datetime"] = f"{start}/{end}"
        if max_cloud_cover is not None:
            body["query"] = {"eo:cloud_cover": {"lte": float(max_cloud_cover)}}
        items = fetch_json(f"{catalog}/search", body).get("features", [])
        if not items:
            return f"No {collection} items found for that area and time."
        if not asset:
            return (
                f"{len(items)} {collection} item(s), newest first:\n" + "\n".join(_item_lines(items))
                + "\nCall add_stac_data again with an asset (and item_ids to pick items) to add them."
            )

        paths = []
        for item in items:
            assets = item.get("assets", {})
            if asset not in assets:
                return (
                    f"**Error:** Item **{item.get('id')}** has no asset **{asset}**. "
                    f"Its image assets: {', '.join(_raster_assets(assets))}"
                )
            paths.append((item.get("id"), _gdal_path(assets[asset]["href"])))
        name = f"{collection} {asset}"
        vrt = _mosaic([p for _, p in paths], name) if len(paths) > 1 else None
        if vrt:
            layers = [QgsRasterLayer(vrt, f"{name} ({len(paths)} items)", "gdal")]
        else:
            layers = [QgsRasterLayer(p, f"{collection} {item_id} {asset}", "gdal") for item_id, p in paths]
        invalid = [lyr.name() for lyr in layers if not lyr.isValid()]
        if invalid:
            return f"**Error:** QGIS could not open: {', '.join(invalid)}."
        add_to_project(layers)
        reply = f"**Success:** Added {', '.join(f'**{lyr.name()}**' for lyr in layers)}."
        if len(paths) > 1 and not vrt:
            reply += " The items are in different coordinate systems, so each is its own layer."
        reply += " The data streams from the web; save_layer keeps a local copy."
        return reply
    except (RequestError, ValueError) as e:
        return f"**Error:** reading the catalog: {e}"
    except RunCancelled:
        raise
    except Exception as e:
        _logger.error(f"Error with STAC data: {e}", exc_info=True)
        return f"**Error:** getting STAC data: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Administrative boundaries (geoBoundaries)
# ─────────────────────────────────────────────────────────────────────────────
@tool
def add_admin_boundaries(country: str, level: int = 1) -> str:
    """
    Add a country's administrative boundaries from geoBoundaries (open
    data): level 0 is the country outline, 1 its states or provinces, 2 the
    districts, 3 and up finer units (not every country has every level).

    Args:
        country: ISO 3166-1 alpha-3 code, e.g. 'NPL' for Nepal, 'CAN' for Canada.
        level: Administrative level, 0 to 5.
    """
    code = (country or "").strip().upper()
    _logger.info(f"Admin boundaries {code} ADM{level}")
    try:
        if not re.fullmatch(r"[A-Z]{3}", code):
            return f"**Error:** Give the country as its 3-letter ISO code (e.g. 'NPL'), not **{country}**."
        if not 0 <= int(level) <= 5:
            return "**Error:** The level must be between 0 and 5."
        try:
            meta = fetch_json(f"{GEOBOUNDARIES_API}/{code}/ADM{int(level)}/")
        except RequestError:
            return f"**Error:** geoBoundaries has no level {level} boundaries for **{code}**."
        if isinstance(meta, list):
            meta = meta[0] if meta else {}
        url = meta.get("simplifiedGeometryGeoJSON") or meta.get("gjDownloadURL")
        if not url:
            return f"**Error:** geoBoundaries has no level {level} boundaries for **{code}**."
        path = os.path.join(QgsProcessingUtils.tempFolder(), f"geoBoundaries-{code}-ADM{int(level)}.geojson")
        with open(path, "wb") as f:
            f.write(fetch(url))
        layers = layers_from_source(path)
        if not layers:
            return f"**Error:** The boundaries of **{code}** could not be read."
        layer = layers[0]
        layer.setName(f"{meta.get('boundaryName') or code} ADM{int(level)}")
        license_text = meta.get("boundaryLicense") or "see geoboundaries.org"
        source = meta.get("boundarySource") or "geoBoundaries"
        metadata = layer.metadata()
        metadata.setRights([f"geoBoundaries ({source}), {license_text}"])
        layer.setMetadata(metadata)
        add_to_project([layer])
        return (
            f"**Success:** Added **{layer.name()}** ({layer.featureCount()} boundaries, simplified "
            f"geometry). Source: {source} via geoBoundaries; license: {license_text}. "
            "It is temporary: save_layer keeps it."
        )
    except RunCancelled:
        raise
    except Exception as e:
        _logger.error(f"Error adding admin boundaries: {e}", exc_info=True)
        return f"**Error:** adding admin boundaries: {e}"


__all__ = [
    "add_stac_data",
    "add_admin_boundaries",
    "add_tiles",
    "add_service_layer",
    "xyz_connections",
]
