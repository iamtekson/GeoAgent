# -*- coding: utf-8 -*-
"""
Reading numbers out of raster layers: band statistics, and the value at a
location. (Vector layers: the calculate tool in filters.py.)

Statistics are computed by QGIS (the same numbers as Layer Properties ▸
Information). They run on a copy of the layer made in the calling thread,
so a large raster doesn't freeze QGIS.
"""
from typing import Optional

from langchain_core.tools import tool
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsCsException,
    QgsMapLayer,
    QgsPointXY,
    QgsProject,
    QgsRasterLayer,
)

from ..logger.processing_logger import get_processing_logger
from ..utils.cancellation import RunCancelled
from ..utils.canvas_refresh import get_qgis_interface, qgis_main_thread
from ..utils.layer_facts import raster_statistics as band_statistics
from ..utils.layer_matching import find_layer
from ..utils.units import crs_summary

_logger = get_processing_logger()


@qgis_main_thread
def _raster(layer_name: str, current_view_only: bool = False):
    """(source, provider, name, bands, extent or None, error) of a raster layer.

    The extent is the current map view in the layer's CRS, when asked for.
    """
    project = QgsProject.instance()
    layer, matched = find_layer(project, layer_name, layer_type=QgsMapLayer.LayerType.RasterLayer)
    if not layer:
        available = [lyr.name() for lyr in project.mapLayers().values() if isinstance(lyr, QgsRasterLayer)]
        return None, None, None, 0, None, (
            f"**Error:** Raster layer **{layer_name}** not found. Raster layers: {', '.join(available) or 'none'}"
        )
    if layer.providerType() != "gdal":
        return None, None, None, 0, None, (
            f"**Error:** **{matched}** is a {layer.providerType()} layer (an image from a web "
            "service), which has no values to read."
        )
    extent = None
    if current_view_only:
        iface = get_qgis_interface()
        if not iface:
            return None, None, None, 0, None, "**Error:** The map view is not available."
        canvas = iface.mapCanvas()
        transform = QgsCoordinateTransform(
            canvas.mapSettings().destinationCrs(), layer.crs(), project
        )
        extent = transform.transformBoundingBox(canvas.extent()).intersect(layer.extent())
        if extent.isEmpty():
            return None, None, None, 0, None, f"**Error:** **{matched}** is not in the current map view."
    return layer.source(), layer.providerType(), matched, layer.bandCount(), extent, ""


@tool
def raster_statistics(layer_name: str, band: int = 1, current_view_only: bool = False) -> str:
    """
    Statistics of a raster layer's values: minimum, maximum, mean, standard
    deviation, sum and number of cells with a value, for the whole raster or
    only the part in the current map view. For statistics per polygon
    (zonal statistics), use Processing mode.

    Args:
        layer_name: Raster layer.
        band: Band number (1 for single-band rasters such as elevation).
        current_view_only: Only the cells inside the current map view.

    Examples:
        - raster_statistics('DEM')
        - raster_statistics('ndvi', current_view_only=True)
    """
    _logger.info(f"Raster statistics of '{layer_name}' band {band} (view only: {current_view_only})")
    try:
        source, provider, name, bands, extent, error = _raster(layer_name, current_view_only)
        if error:
            return error
        if not 1 <= band <= bands:
            return f"**Error:** **{name}** has {bands} band(s); band {band} doesn't exist."
        layer = QgsRasterLayer(source, name, provider)  # own copy, in this thread
        stats = band_statistics(layer, band, extent)
        if stats.elementCount == 0:
            return f"**Result:** **{name}** band {band} has no cells with a value in that area."
        area = "the current map view" if extent is not None else "the whole raster"
        return (
            f"**Result:** **{name}** band {band}, over {area}:\n"
            f"- minimum {stats.minimumValue:.6g}, maximum {stats.maximumValue:.6g}\n"
            f"- mean {stats.mean:.6g}, standard deviation {stats.stdDev:.6g}\n"
            f"- sum {stats.sum:.6g} over {stats.elementCount:,} cells with a value\n"
            f"Cell size {layer.rasterUnitsPerPixelX():.6g} x {layer.rasterUnitsPerPixelY():.6g} "
            f"({crs_summary(layer.crs())}). Values are in the raster's own units."
        )
    except RunCancelled:
        raise
    except Exception as e:
        _logger.error(f"Error computing raster statistics: {e}", exc_info=True)
        return f"**Error:** computing raster statistics: {e}"


@qgis_main_thread
def _values_at(layer_name: str, point: QgsPointXY, crs: QgsCoordinateReferenceSystem) -> str:
    project = QgsProject.instance()
    layer, matched = find_layer(project, layer_name, layer_type=QgsMapLayer.LayerType.RasterLayer)
    if not layer:
        available = [lyr.name() for lyr in project.mapLayers().values() if isinstance(lyr, QgsRasterLayer)]
        return f"**Error:** Raster layer **{layer_name}** not found. Raster layers: {', '.join(available) or 'none'}"
    outside = f"**Error:** That location is outside **{matched}**."
    try:
        location = QgsCoordinateTransform(crs, layer.crs(), project).transform(point)
    except QgsCsException:  # not even in the area of the layer's CRS
        return outside
    if not layer.extent().contains(location):
        return outside
    provider = layer.dataProvider()
    values = []
    for band in range(1, min(layer.bandCount(), 20) + 1):
        value, ok = provider.sample(location, band)
        values.append(f"band {band}: {value:.6g}" if ok else f"band {band}: no value (no data)")
    return f"**Result:** **{matched}** at {point.x():.6g}, {point.y():.6g} ({crs.authid()}): " + "; ".join(values)


@tool
def raster_value_at(
    layer_name: str,
    x: Optional[float] = None,
    y: Optional[float] = None,
    crs: str = "EPSG:4326",
    place: str = "",
) -> str:
    """
    The value of a raster at one location, e.g. the elevation of a place.
    Give coordinates (by default longitude as x and latitude as y), or a
    place name, which is looked up with QGIS's OpenStreetMap geocoder.

    Args:
        layer_name: Raster layer.
        x: Longitude, or x in *crs*.
        y: Latitude, or y in *crs*.
        crs: Coordinate system of x and y, e.g. 'EPSG:4326' (default) or the map's.
        place: A place name instead of coordinates, e.g. 'Pokhara, Nepal'.

    Examples:
        - raster_value_at('DEM', x=85.32, y=27.71)
        - raster_value_at('DEM', place='Pokhara, Nepal')
    """
    _logger.info(f"Raster value of '{layer_name}' at {place or (x, y)} ({crs})")
    try:
        target_crs = QgsCoordinateReferenceSystem(crs)
        if place:
            from .io import _geocode, _lonlat

            results = _geocode(place)
            if not results:
                return f"**Error:** No place found for **{place}**. Try adding the region or country."
            x, y = _lonlat(results[0])
            target_crs = QgsCoordinateReferenceSystem("EPSG:4326")
        if x is None or y is None:
            return "**Error:** Give x and y, or a place name."
        if not target_crs.isValid():
            return f"**Error:** Unknown coordinate system **{crs}**."
        return _values_at(layer_name, QgsPointXY(float(x), float(y)), target_crs)
    except RunCancelled:
        raise
    except Exception as e:
        _logger.error(f"Error reading raster value: {e}", exc_info=True)
        return f"**Error:** reading raster value: {e}"


__all__ = ["raster_statistics", "raster_value_at"]
