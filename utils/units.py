# -*- coding: utf-8 -*-
"""
Coordinate systems and distance units.

Distances in QGIS algorithms are in the units of the layer's coordinate
system. The model is asked for distances in meters; these helpers say what a
layer's units are, convert meters into them, and pick a local metric CRS
(the UTM zone of the data) for layers measured in degrees, where "500 m"
can't be expressed as a fixed number of degrees.
"""
import math
from typing import Optional, Tuple

from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsProject,
    QgsRectangle,
    QgsUnitTypes,
)

_WGS84 = "EPSG:4326"


def crs_summary(crs: QgsCoordinateReferenceSystem) -> str:
    """'EPSG:4326, degrees' style description of *crs* and its units."""
    if crs is None or not crs.isValid():
        return "no coordinate system"
    name = crs.authid() or crs.description() or "custom coordinate system"
    return f"{name}, {QgsUnitTypes.toString(crs.mapUnits())}"


def meters_per_unit(unit_text: str) -> Optional[float]:
    """How many meters one *unit_text* is; None for degrees.

    Uses QGIS's own unit names ('meters', 'kilometers', 'km', 'feet', 'miles',
    ...). Anything QGIS doesn't recognize is taken as meters, the unit the
    model is asked to use.
    """
    text = (unit_text or "").strip().lower()
    unit = None
    for parse in (QgsUnitTypes.decodeDistanceUnit, QgsUnitTypes.stringToDistanceUnit):
        parsed, ok = parse(text)
        if ok:
            unit = parsed
            break
    if unit is None:
        return 1.0
    if unit == Qgis.DistanceUnit.Degrees:
        return None
    if unit == Qgis.DistanceUnit.Unknown:
        return 1.0
    return QgsUnitTypes.fromUnitToUnitFactor(unit, Qgis.DistanceUnit.Meters)


def meters_to_crs_units(meters: float, crs: QgsCoordinateReferenceSystem) -> Optional[float]:
    """*meters* in the linear units of a projected *crs*; None if it has none
    (degrees, or unknown units)."""
    unit = crs.mapUnits()
    if crs.isGeographic() or unit in (Qgis.DistanceUnit.Degrees, Qgis.DistanceUnit.Unknown):
        return None
    return meters * QgsUnitTypes.fromUnitToUnitFactor(Qgis.DistanceUnit.Meters, unit)


def crs_works(crs: QgsCoordinateReferenceSystem) -> bool:
    """False when QGIS can't transform coordinates from *crs*.

    QGIS then leaves coordinates as they are without an error: a
    reprojection would copy them unchanged. (It happens to a coordinate
    system made in a thread that has ended; see llm/worker.py.)
    """
    if not crs.isValid():
        return True  # nothing to transform
    other = "EPSG:3857" if crs.authid() == "EPSG:4326" else "EPSG:4326"
    transform = QgsCoordinateTransform(crs, QgsCoordinateReferenceSystem(other), QgsProject.instance())
    return transform.isValid()


def _lonlat_extent(extent: QgsRectangle, crs: QgsCoordinateReferenceSystem) -> Optional[QgsRectangle]:
    if extent is None or extent.isNull() or not crs.isValid():
        return None
    wgs84 = QgsCoordinateReferenceSystem(_WGS84)
    if crs == wgs84:
        return QgsRectangle(extent)
    transform = QgsCoordinateTransform(crs, wgs84, QgsProject.instance())
    return transform.transformBoundingBox(extent)


def local_metric_crs(
    extent: QgsRectangle, crs: QgsCoordinateReferenceSystem
) -> Tuple[Optional[QgsCoordinateReferenceSystem], float]:
    """The UTM zone (or polar stereographic CRS) at the center of *extent*.

    Returns (crs or None, span): span is the larger side of the extent in
    degrees, so callers can say when the data is too large for one zone to
    be accurate far from its center.
    """
    lonlat = _lonlat_extent(extent, crs)
    if lonlat is None:
        return None, 0.0
    center = lonlat.center()
    lon, lat = center.x(), center.y()
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return None, 0.0
    if lat >= 84.0:
        code = 32661  # UPS North
    elif lat <= -80.0:
        code = 32761  # UPS South
    else:
        zone = int((lon + 180.0) // 6.0) % 60 + 1
        code = (32600 if lat >= 0 else 32700) + zone
    target = QgsCoordinateReferenceSystem(f"EPSG:{code}")
    span = max(lonlat.width(), lonlat.height())
    return (target if target.isValid() else None), span


__all__ = [
    "crs_works",
    "crs_summary",
    "meters_per_unit",
    "meters_to_crs_units",
    "local_metric_crs",
]
