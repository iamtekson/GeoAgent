# -*- coding: utf-8 -*-
"""
Short factual descriptions of result layers, for the run summary.

Without them the summary only knows the names of the layers a run produced.
With them it can answer "how many ...?" and "what is the average ...?":
feature counts, the rows of small result tables (e.g. a statistic per
district), and the band statistics of rasters.
"""
from qgis.core import Qgis, QgsProject, QgsRasterLayer, QgsRectangle, QgsVectorLayer, QgsWkbTypes

from .canvas_refresh import qgis_main_thread
from .units import crs_summary

# Raster statistics are estimated from this many pixels at most (fast on any
# size of raster; exact for smaller ones)
RASTER_SAMPLE = 250_000


def _short(value, width: int = 40) -> str:
    text = str(value)
    return text if len(text) <= width else text[: width - 1] + "…"


def _vector_facts(layer: QgsVectorLayer, max_rows: int, max_columns: int) -> str:
    count = layer.featureCount()
    kind = (
        QgsWkbTypes.geometryDisplayString(layer.geometryType())
        if layer.isSpatial()
        else "table"
    )
    text = f"{layer.name()}: {count} feature(s) ({kind}, {crs_summary(layer.crs())})"
    fields = layer.fields()
    if 0 < count <= max_rows and fields.count():
        names = [f.name() for f in fields][:max_columns]
        rows = []
        for feature in layer.getFeatures():
            rows.append("; ".join(f"{n}={_short(feature[n])}" for n in names))
        text += ". Rows: " + " | ".join(rows)
    return text


def raster_statistics(layer: QgsRasterLayer, band: int = 1, extent: QgsRectangle = None, sample: int = 0):
    """QGIS band statistics (min, max, mean, std dev, sum, count) of *band*."""
    statistic = getattr(Qgis, "RasterBandStatistic", None)
    if statistic is not None:
        every = statistic.All
    else:  # QGIS before 3.36
        from qgis.core import QgsRasterBandStats

        every = QgsRasterBandStats.Stats.All
    return layer.dataProvider().bandStatistics(band, every, extent or QgsRectangle(), sample)


def _raster_facts(layer: QgsRasterLayer) -> str:
    provider = layer.dataProvider()
    width, height = layer.width(), layer.height()
    text = (
        f"{layer.name()}: raster {width} x {height} pixels, {layer.bandCount()} band(s), "
        f"{crs_summary(layer.crs())}"
    )
    if provider is None or provider.name() not in ("gdal",):
        return text  # web layers: no values to summarize
    stats = raster_statistics(layer, 1, sample=RASTER_SAMPLE)
    approx = "approximately " if width * height > RASTER_SAMPLE else ""
    text += (
        f". Band 1 values {approx}from {stats.minimumValue:.6g} to {stats.maximumValue:.6g}, "
        f"mean {stats.mean:.6g}"
    )
    return text


@qgis_main_thread
def describe_result(layer_id: str, max_rows: int = 10, max_columns: int = 8) -> str:
    """One line about a result layer ('' if it isn't in the project)."""
    layer = QgsProject.instance().mapLayer(layer_id)
    if layer is None:
        return ""
    if isinstance(layer, QgsVectorLayer):
        return _vector_facts(layer, max_rows, max_columns)
    if isinstance(layer, QgsRasterLayer):
        return _raster_facts(layer)
    return f"{layer.name()} ({type(layer).__name__})"


__all__ = ["describe_result", "raster_statistics"]
