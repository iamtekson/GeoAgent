# -*- coding: utf-8 -*-
"""
Data I/O tools for QGIS project and layer operations.
Provides tools for adding, removing, and other operations (zooming, reading attributes, etc.) to layers and projects.
"""
import os
from typing import Optional
from qgis.core import (
    QgsCoordinateTransform,
    QgsGeocoderContext,
    QgsNominatimGeocoder,
    QgsProject,
    QgsVectorLayer,
    QgsRasterLayer,
    QgsMapLayer,
)

# show confirmation dialog
from qgis.PyQt.QtWidgets import QMessageBox

# langchain tool decorator
from langchain_core.tools import tool
from ..utils.canvas_refresh import get_qgis_interface, qgis_main_thread
from ..utils.layer_matching import find_layer
from ..utils.layer_columns import describe_column

# logger for this module
from ..logger.processing_logger import get_processing_logger
from ..utils.cancellation import RunCancelled
from ..utils.layer_loading import add_to_project, layers_from_source
from ..utils.units import crs_summary

_logger = get_processing_logger()


@qgis_main_thread
def _confirm(title: str, text: str) -> bool:
    """Ask the user a Yes/No question (default No); True for Yes."""
    iface = get_qgis_interface()
    box = QMessageBox(iface.mainWindow() if iface else None)
    box.setWindowTitle(title)
    box.setText(text)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
    box.setDefaultButton(QMessageBox.StandardButton.No)
    box.setIcon(QMessageBox.Icon.Warning)
    return box.exec() == QMessageBox.StandardButton.Yes


def _is_temporary(layer) -> bool:
    """True if the layer's data lives only in this QGIS session (memory
    layers, files in the temporary folder such as processing results)."""
    is_temporary = getattr(layer, "isTemporary", None)
    if is_temporary is not None:
        return bool(is_temporary())
    return layer.providerType() == "memory"  # QGIS before 3.18


def _temporary_layers(project) -> list:
    """Names of layers whose data lives only in this QGIS session."""
    return [layer.name() for layer in project.mapLayers().values() if _is_temporary(layer)]


def _may_close_project(project, action: str) -> bool:
    """Before *action* closes the current project: ask if work would be lost.

    Unsaved changes and temporary layers (results that were never saved to a
    file) are lost when the project is cleared.
    """
    losses = []
    if project.isDirty():
        losses.append("unsaved changes to the current project")
    temporary = _temporary_layers(project)
    if temporary:
        shown = ", ".join(temporary[:5]) + (f" and {len(temporary) - 5} more" if len(temporary) > 5 else "")
        losses.append(f"{len(temporary)} temporary layer(s) that were never saved to a file ({shown})")
    if not losses:
        return True
    return _confirm(
        "Close the current project?",
        f"{action} closes the current project. You would lose:\n- "
        + "\n- ".join(losses)
        + "\n\nContinue anyway?",
    )


@tool
def add_layer_to_qgis(
    path_or_url: str,
    layer_name: Optional[str] = None,
    include_subfolders: bool = False,
    service: str = "",
    service_layer: str = "",
) -> str:
    """
    Add layers to QGIS from a file, folder, URL, tile basemap or web service.
    - Files, folders, URLs: QGIS detects the format (vector, raster, mesh,
      point cloud). Every layer of a multi-layer file such as a GeoPackage is
      added, or just one with '|layername=<table>'. For a folder, every layer
      QGIS's Browser shows in it.
    - Basemaps: an XYZ tile URL with {z}/{x}/{y}, or the name of a tile
      connection saved in QGIS (e.g. 'OpenStreetMap'); added below the other
      layers.
    - Web services: set service to 'WMS', 'WMTS', 'WFS' or 'OGC API
      Features' and give the service URL. Without service_layer, the
      service's layers are listed so you can pick one.

    Args:
        path_or_url: File, folder, URL, tile URL or saved tile connection name.
        layer_name: Optional name for the new layer (when one layer is added).
        include_subfolders: For a folder, also add the layers in its subfolders.
        service: For a web service: 'WMS', 'WMTS', 'WFS' or 'OGC API Features'.
        service_layer: The service's layer to add, as listed.

    Examples:
        - add_layer_to_qgis('/data/cities.shp')
        - add_layer_to_qgis('/data/shapefiles', include_subfolders=True)
        - add_layer_to_qgis('/data/city.gpkg|layername=roads')
        - add_layer_to_qgis('OpenStreetMap')
        - add_layer_to_qgis('https://demo.pygeoapi.io/master', service='OGC API Features', service_layer='lakes')
    """
    _logger.info(f"Adding layer to QGIS: {path_or_url} {service} {service_layer}".strip())
    try:
        from .web_data import add_service_layer, add_tiles, xyz_connections

        if service:
            return add_service_layer(path_or_url, service, service_layer, layer_name)
        tiles = add_tiles(path_or_url, layer_name)
        if tiles is not None:
            return tiles

        # Reading/downloading runs here, off the QGIS main thread, so QGIS
        # stays responsive; only adding the finished layers runs on it
        layers = layers_from_source(path_or_url, include_subfolders)
        if not layers:
            _logger.error(f"Failed to load a layer from '{path_or_url}'")
            saved = ", ".join(xyz_connections())
            hint = f" Saved tile basemaps: {saved}." if saved else ""
            return (
                f"**Error:** Failed to load layer **{path_or_url}**. "
                f"QGIS found no layer it could read there.{hint}"
            )

        if layer_name and len(layers) == 1:
            layers[0].setName(layer_name)

        added = []
        for layer in layers:
            if not layer.name():  # sources read directly (e.g. URLs) come unnamed
                layer.setName(os.path.splitext(os.path.basename(path_or_url.split("|")[0]))[0] or path_or_url)
            if isinstance(layer, QgsVectorLayer):
                added.append(f"**{layer.name()}** (vector, {layer.featureCount()} features)")
            elif isinstance(layer, QgsRasterLayer):
                added.append(f"**{layer.name()}** (raster)")
            else:
                added.append(f"**{layer.name()}** ({type(layer).__name__})")
        add_to_project(layers)
        _logger.info(f"Added {len(layers)} layer(s) from '{path_or_url}'")
        shown = ", ".join(added[:20]) + (f", and {len(added) - 20} more" if len(added) > 20 else "")
        return f"**Success:** Added {len(added)} layer(s) to QGIS: {shown}."

    except RunCancelled:
        raise
    except Exception as e:
        _logger.error(f"Error adding layer: {str(e)}", exc_info=True)
        return f"**Error:** adding layer: {str(e)}"


@tool
@qgis_main_thread
def list_qgis_layers(include_invisible: bool = True) -> str:
    """
    List all layers currently loaded in the QGIS project.

    Args:
        include_invisible: If True, includes both visible and invisible layers. If False, only visible layers.

    Returns:
        Formatted string with layer information including name, type, feature count, and visibility.

    Examples:
        - list_qgis_layers()
        - list_qgis_layers(include_invisible=False)
    """
    _logger.info(f"Listing QGIS layers (include_invisible={include_invisible})")
    try:
        project = QgsProject.instance()
        layers = project.mapLayers().values()

        if not layers:
            _logger.debug("No layers found in current project")
            return "No layers found in the current QGIS project."

        layer_info = []
        layer_info.append(f"Total layers in project: {len(layers)}\n")
        layer_info.append("=" * 80)

        for idx, layer in enumerate(layers, 1):
            # Check visibility
            layer_tree_layer = project.layerTreeRoot().findLayer(layer.id())
            is_visible = layer_tree_layer.isVisible() if layer_tree_layer else True

            # Skip invisible layers if requested
            if not include_invisible and not is_visible:
                continue

            # Get layer type
            if layer.type() == QgsMapLayer.LayerType.VectorLayer:
                layer_type = "Vector"
                geometry_type = (
                    layer.geometryType().name
                    if hasattr(layer.geometryType(), "name")
                    else str(layer.geometryType())
                )
                feature_count = layer.featureCount()
                extra_info = f"Geometry: {geometry_type}, Features: {feature_count}"
            elif layer.type() == QgsMapLayer.LayerType.RasterLayer:
                layer_type = "Raster"
                width = layer.width()
                height = layer.height()
                extra_info = f"Size: {width}x{height} pixels"
            else:
                layer_type = "Other"
                extra_info = ""

            visibility = "Visible" if is_visible else "Hidden"

            layer_info.append(f"\n{idx}. {layer.name()}")
            layer_info.append(f"   Type: {layer_type}")
            layer_info.append(f"   Status: {visibility}")
            layer_info.append(f"   {extra_info}")
            layer_info.append(f"   CRS: {crs_summary(layer.crs())}")
            layer_info.append(f"   Source: {layer.source()}")

        _logger.info(f"Listed {len(layers)} layer(s) from project")
        return "\n".join(layer_info)

    except Exception as e:
        _logger.error(f"Error listing layers: {str(e)}", exc_info=True)
        return f"**Error:** listing layers: {str(e)}"


@tool
@qgis_main_thread
def zoom_to_layer(layer_name: str) -> str:
    """
    Zoom the QGIS map canvas to the extent of the specified layer.

    Args:
        layer_name: Name of the layer to zoom to.

    Returns:
        Success message or error message.

    Examples:
        - zoom_to_layer('cities')
        - zoom_to_layer('roads')
    """
    _logger.info(f"Zooming to layer: {layer_name}")
    try:
        iface = get_qgis_interface()
        if not iface:
            return "**Error:** QGIS interface not initialized. Cannot zoom to layer."

        project = QgsProject.instance()

        # Find layer by name (fuzzy match to tolerate spacing/casing/extra words)
        layer, matched_name = find_layer(project, layer_name)

        if not layer:
            available_layers = [lyr.name() for lyr in project.mapLayers().values()]
            return f"**Error:** Layer **{layer_name}** not found. Available layers: {', '.join(available_layers)}"

        # Zoom to layer extent using the map canvas
        iface.setActiveLayer(layer)
        iface.zoomToActiveLayer()

        # refresh canvas
        iface.mapCanvas().refresh()

        _logger.info(f"Successfully zoomed to layer '{matched_name}'")
        return f"**Success:** Zoomed to layer **{matched_name}**."

    except Exception as e:
        _logger.error(f"Error zooming to layer: {str(e)}", exc_info=True)
        return f"**Error:** zooming to layer: {str(e)}"


def _geocode(place: str) -> list:
    """Places matching *place*, from QGIS's OpenStreetMap (Nominatim) geocoder."""
    context = QgsGeocoderContext(QgsProject.instance().transformContext())
    return [r for r in QgsNominatimGeocoder().geocodeString(place, context) if r.isValid()]


def _lonlat(result):
    """(longitude, latitude) of a geocoder result, in WGS 84."""
    from qgis.core import QgsCoordinateReferenceSystem

    point = result.geometry().centroid().asPoint()
    wgs84 = QgsCoordinateReferenceSystem("EPSG:4326")
    if result.crs() != wgs84:
        point = QgsCoordinateTransform(result.crs(), wgs84, QgsProject.instance()).transform(point)
    return point.x(), point.y()


@qgis_main_thread
def _zoom_canvas_to(result) -> str:
    """Zoom the map canvas to a geocoder result; '' or an error message."""
    iface = get_qgis_interface()
    if not iface:
        return "**Error:** QGIS interface not initialized. Cannot zoom."
    canvas = iface.mapCanvas()
    transform = QgsCoordinateTransform(
        result.crs(), canvas.mapSettings().destinationCrs(), QgsProject.instance()
    )
    if result.viewport().isEmpty():  # a point without an extent: keep the scale
        canvas.setCenter(transform.transform(result.geometry().centroid().asPoint()))
    else:
        canvas.setExtent(transform.transformBoundingBox(result.viewport()))
    canvas.refresh()
    return ""


@tool
def zoom_to_place(place: str) -> str:
    """
    Zoom the map to a place by its name (country, city, address, landmark),
    found with QGIS's OpenStreetMap (Nominatim) geocoder; needs internet.
    No layer is needed or added. The reply gives the place's longitude and
    latitude.

    Args:
        place: Place name, ideally with its region or country, e.g. 'Kathmandu, Nepal'.

    Examples:
        - zoom_to_place('Kathmandu, Nepal')
        - zoom_to_place('Eiffel Tower, Paris')
    """
    _logger.info(f"Zooming to place: {place}")
    try:
        # The lookup runs here, off the main thread; only the zoom runs on it
        results = _geocode(place)
        if not results:
            return f"**Error:** No place found for **{place}**. Try adding the region or country."
        error = _zoom_canvas_to(results[0])
        if error:
            return error
        lon, lat = _lonlat(results[0])
        reply = (
            f"**Success:** Zoomed to **{results[0].identifier()}** "
            f"(longitude {lon:.5f}, latitude {lat:.5f})."
        )
        others = [r.identifier() for r in results[1:4]]
        if others:
            reply += " Other places with that name: " + "; ".join(others)
        _logger.info(f"Zoomed to '{results[0].identifier()}'")
        return reply
    except Exception as e:
        _logger.error(f"Error zooming to place: {str(e)}", exc_info=True)
        return f"**Error:** zooming to place: {str(e)}"


@tool
@qgis_main_thread
def get_layer_columns(layer_name: str) -> str:
    """
    Get column names and types from a vector layer to help answer queries.

    Args:
        layer_name: Name of the layer to inspect.

    Returns:
        Formatted string with column names, types, and sample statistics.

    Examples:
        - get_layer_columns('cities')
        - get_layer_columns('roads')
    """
    _logger.info(f"Getting columns for layer: {layer_name}")
    try:
        project = QgsProject.instance()

        # Find layer by name (fuzzy match to tolerate spacing/casing/extra words)
        layer, matched_name = find_layer(project, layer_name)

        if not layer:
            available_layers = [lyr.name() for lyr in project.mapLayers().values()]
            return f"**Error:** Layer **{layer_name}** not found. Available layers: {', '.join(available_layers)}"

        # Check if it's a vector layer
        if layer.type() != QgsMapLayer.LayerType.VectorLayer:
            _logger.error(f"Layer '{matched_name}' is not a vector layer")
            return f"**Error:** **{matched_name}** is not a vector layer. Column information is only available for vector layers."

        # Get fields
        fields = layer.fields()

        if fields.count() == 0:
            _logger.debug(f"Layer '{matched_name}' has no attribute fields")
            return f"Layer '{matched_name}' has no attribute fields."

        column_info = []
        column_info.append(f"Layer: {matched_name}")
        column_info.append(f"Total columns: {fields.count()}")
        column_info.append(f"Total features: {layer.featureCount()}")
        column_info.append(
            f"Geometry type: {layer.geometryType().name if hasattr(layer.geometryType(), 'name') else str(layer.geometryType())}"
        )
        column_info.append("\n" + "=" * 80)
        column_info.append("\nColumn Details:")
        column_info.append("-" * 80)

        # Each column with some of its values (or its range), so filters use
        # real names and values ("Motorway" vs "motorway")
        for index, field in enumerate(fields):
            column_info.append(f"\n{index + 1}. {describe_column(layer, index, samples=10)}")
            if field.alias():
                column_info.append(f"   Alias: {field.alias()}")

        _logger.info(f"Retrieved {fields.count()} columns from layer '{matched_name}'")
        return "\n".join(column_info)

    except Exception as e:
        _logger.error(f"Error getting layer columns: {str(e)}", exc_info=True)
        return f"**Error:** getting layer columns: {str(e)}"


@tool
@qgis_main_thread
def remove_layer(layer_name: str) -> str:
    """
    Remove a layer from the QGIS project.
    Shows a confirmation dialog asking the user if they really want to remove the layer.

    Args:
        layer_name: Name of the layer to remove.

    Returns:
        Success message or error message.

    Examples:
        - remove_layer('cities')
        - remove_layer('temporary_layer')
    """
    _logger.info(f"Removing layer: {layer_name}")
    try:
        iface = get_qgis_interface()
        if not iface:
            return "**Error:** QGIS interface not initialized. Cannot remove layer."

        project = QgsProject.instance()

        # Find layer by name (fuzzy match to tolerate spacing/casing/extra words)
        layer, matched_name = find_layer(project, layer_name)

        if not layer:
            available_layers = [lyr.name() for lyr in project.mapLayers().values()]
            _logger.error(
                f"Layer '{layer_name}' not found. Available: {', '.join(available_layers)}"
            )
            return f"**Error:** Layer **{layer_name}** not found. Available layers: {', '.join(available_layers)}"

        layer_id = layer.id()

        if not _confirm(
            "Remove Layer",
            f"Do you really want to remove the layer '{matched_name}' from the project?",
        ):
            _logger.info(f"Removing layer '{matched_name}' cancelled by the user")
            return f"**Cancelled:** The user chose to keep the layer **{matched_name}**."

        project.removeMapLayer(layer_id)
        iface.mapCanvas().refresh()
        _logger.info(f"Successfully removed layer '{matched_name}' from project")
        return f"**Success:** Layer **{matched_name}** has been removed from the project."

    except Exception as e:
        _logger.error(f"Error removing layer: {str(e)}", exc_info=True)
        return f"**Error:** Failed to remove layer **{layer_name}**: {str(e)}"


@tool
@qgis_main_thread
def create_new_qgis_project(path: str, project_name: Optional[str] = None) -> str:
    """
    Create a new QGIS project and save it to a file.

    Args:
        path: File path to save the project (e.g., '/path/to/project.qgs' or '/path/to/project.qgz')
        project_name: Optional project name/title. Uses the filename if nothing is provided.

    Returns:
        Success message with project path or error message.

    Examples:
        - create_new_qgis_project('/geoagent/my_project.qgs')
        - create_new_qgis_project('/geoagent/test_project.qgz', 'QGIS Test Project')
    """
    _logger.info(f"Creating new QGIS project: {path}")
    try:
        project = QgsProject.instance()

        # validate file extensions (before anything is closed)
        valid_extensions = [".qgs", ".qgz"]
        file_ext = os.path.splitext(path.lower())[1]

        if file_ext not in valid_extensions:
            _logger.error(f"Invalid file extension: {file_ext}")
            return f"**Error:** Invalid file extension **{file_ext}**. Use '.qgs' or '.qgz' for QGIS project files."

        if not _may_close_project(project, "Creating a new project"):
            return "**Cancelled:** The user chose to keep the current project open; no new project was created."

        # clear current project
        project.clear()

        # set project title
        if project_name:
            project.setTitle(project_name)
        else:
            project.setTitle(os.path.splitext(os.path.basename(path))[0])

        # create directory if needed
        project_dir = os.path.dirname(path)
        if project_dir and not os.path.exists(project_dir):
            _logger.debug(f"Creating project directory: {project_dir}")
            os.makedirs(project_dir)

        # main logic to save project
        project.setFileName(path)
        project.write(path)
        _logger.info(f"Successfully created project at '{path}'")
        return f"**Success:** Created new project at **{path}**"

    except Exception as e:
        _logger.error(f"Error creating project: {str(e)}", exc_info=True)
        return f"**Error:** creating project: {str(e)}"


@tool
@qgis_main_thread
def save_qgis_project(path: Optional[str] = None) -> str:
    """
    Save the current QGIS project to a file.

    Args:
        path: Optional file path to save the project. If not provided, saves to the current project location.
              Can be '.qgs' or '.qgz' format.

    Returns:
        Success message with project path or error message.

    Examples:
        - save_qgis_project('/geoagent/my_project.qgs')
        - save_qgis_project('D:/geoagent/project_backup.qgz')
    """
    _logger.info(f"Saving new QGIS project: {path}")
    try:
        project = QgsProject.instance()

        # uses current project file if no path is provided
        if not path:
            path = project.fileName()
            if not path:
                return "**Error:** No file path specified and project has not been saved before. Please provide a file path."
        else:
            # convert relative path to absolute path
            path = os.path.abspath(path)

        # validate file extensions
        valid_extensions = [".qgs", ".qgz"]
        file_ext = os.path.splitext(path.lower())[1]
        if file_ext not in valid_extensions:
            return f"**Error:** Invalid file extension '{file_ext}'. Use '.qgs' or '.qgz' for QGIS project files."

        project_dir = os.path.dirname(path)
        if project_dir and not os.path.exists(project_dir):
            os.makedirs(project_dir)

        # update project file path if saving to a new location
        if path != project.fileName():
            project.setFileName(path)

        # saves the project
        success = project.write(path)

        if success:
            reply = f"**Success:** Project saved to **{path}**"
            temporary = _temporary_layers(project)
            if temporary:
                reply += (
                    f"\nNote: {len(temporary)} layer(s) hold temporary data that the project file "
                    f"doesn't keep: {', '.join(temporary[:10])}. Save them with save_layer to keep them."
                )
            return reply
        else:
            return f"**Error:** Failed to save project to **{path}**. Check file permissions and path validity."

    except Exception as e:
        return f"**Error:** saving project: {str(e)}"


@qgis_main_thread
def _layer_to_save(layer_name: str):
    """(layer id, name, kind, temporary, error) of the layer to save."""
    project = QgsProject.instance()
    layer, matched = find_layer(project, layer_name)
    if not layer:
        available = ", ".join(lyr.name() for lyr in project.mapLayers().values())
        return None, None, None, False, f"**Error:** Layer **{layer_name}** not found. Available layers: {available}"
    if isinstance(layer, QgsVectorLayer):
        kind = "vector"
    elif isinstance(layer, QgsRasterLayer) and layer.providerType() == "gdal":
        kind = "raster"
    else:
        return None, None, None, False, (
            f"**Error:** **{matched}** is a {layer.providerType()} layer (for example a web map "
            "service), which can't be saved as a file."
        )
    return layer.id(), matched, kind, _is_temporary(layer), ""


@qgis_main_thread
def _switch_to_file(layer_id: str, source: str, provider: str) -> None:
    """Make a temporary layer read from its saved file (style and place kept)."""
    from qgis.core import QgsDataProvider

    layer = QgsProject.instance().mapLayer(layer_id)
    if layer is None:
        return
    options = QgsDataProvider.ProviderOptions()
    options.transformContext = QgsProject.instance().transformContext()
    layer.setDataSource(source, layer.name(), provider, options)


@tool
def save_layer(layer_name: str, path: str) -> str:
    """
    Save a layer to a file, so it is kept after QGIS closes. The format
    comes from the extension: .gpkg, .shp, .geojson, .fgb, .csv, .kml, ...
    for vector layers, .tif for rasters. A temporary layer (such as a
    processing result) then reads from the saved file, keeping its style and
    place in the layer list. Asks the user before replacing an existing file.

    Args:
        layer_name: Layer to save.
        path: File to write, e.g. 'C:/data/buffers.gpkg'.

    Examples:
        - save_layer('Buffered', 'C:/results/river_buffers.gpkg')
        - save_layer('Result - slope', 'C:/results/slope.tif')
    """
    _logger.info(f"Saving layer '{layer_name}' to {path}")
    try:
        layer_id, name, kind, temporary, error = _layer_to_save(layer_name)
        if error:
            return error
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.splitext(path)[1]:
            return "**Error:** Give the file an extension, which sets its format (e.g. .gpkg or .tif)."
        if os.path.exists(path) and not _confirm(
            "Replace File", f"The file already exists:\n\n{path}\n\nReplace it with the layer '{name}'?"
        ):
            return f"**Cancelled:** The user chose not to replace **{path}**."
        folder = os.path.dirname(path)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)

        from .geoprocessing import run_algorithm

        if kind == "vector":
            result = run_algorithm("native:savefeatures", {"INPUT": layer_id, "OUTPUT": path})
            source, provider = str(result.get("OUTPUT") or path), "ogr"
        else:
            result = run_algorithm("gdal:translate", {"INPUT": layer_id, "OUTPUT": path})
            source, provider = str(result.get("OUTPUT") or path), "gdal"

        if not layers_from_source(source):
            return f"**Error:** Saving **{name}** to **{path}** didn't produce a readable file."
        reply = f"**Success:** Saved **{name}** to **{path}**."
        if temporary:
            _switch_to_file(layer_id, source, provider)
            reply += " The layer in your project now reads from this file, so it is kept after QGIS closes."
        _logger.info(f"Saved '{name}' to {path}")
        return reply
    except RunCancelled:
        raise
    except Exception as e:
        _logger.error(f"Error saving layer: {str(e)}", exc_info=True)
        return f"**Error:** saving layer: {str(e)}"


@tool
@qgis_main_thread
def load_qgis_project(path: str) -> str:
    """
    Loads an existing QGIS project file.

    Args:
        path: File path to the QGIS project file (e.g., '/path/to/project.qgs' or '/path/to/project.qgz')

    Returns:
        Success message with project details or error message.

    Examples:
    - load_qgis_project('/geoagent/my_project.qgs')
    - load_qgis_project('C:/Users/asus/geoagent/map_project.qgz')
    """
    _logger.info(f"Loading QGIS project: {path}")
    try:
        if not os.path.exists(path):
            _logger.error(f"Project file not found: {path}")
            return f"**Error:** Project file '{path}' does not exist."

        valid_extensions = [".qgs", ".qgz"]
        file_ext = os.path.splitext(path.lower())[1]

        if file_ext not in valid_extensions:
            _logger.error(f"Invalid project file extension: {file_ext}")
            return f"**Error:** Invalid file extension '{file_ext}'. Expected '.qgs' or '.qgz' file."

        project = QgsProject.instance()
        if not _may_close_project(project, f"Loading '{os.path.basename(path)}'"):
            return "**Cancelled:** The user chose to keep the current project open; nothing was loaded."
        project.clear()
        success = project.read(path)
        if not success:
            _logger.error(f"Failed to load project from '{path}'")
            return f"**Error:** Failed to load project from '{path}'. The project file may be corrupted, inaccessible, or invalid."
        _logger.info(f"Successfully loaded project from '{path}'")
        return f"**Success:** Loaded project from **{path}** with {len(project.mapLayers())} layers."

    except Exception as e:
        _logger.error(f"Error loading project: {str(e)}", exc_info=True)
        return f"**Error:** loading project: {str(e)}"


@tool
@qgis_main_thread
def delete_existing_project(path: str) -> str:
    """
    Delete an existing QGIS project file from disk. The user is asked to
    confirm first.

    Args:
        path: File path to the QGIS project file to delete (e.g., '/path/to/project.qgs' or '/path/to/project.qgz')

    Returns:
        Success message or error message.

    Examples:
        - delete_existing_project('/geoagent/old_project.qgs')
        - delete_existing_project('/geoagent/temp_analysis.qgz')
    """
    _logger.info(f"Deleting QGIS project: {path}")
    try:

        if not os.path.exists(path):
            _logger.error(f"Project file not found: {path}")
            return f"**Error:** Project file '{path}' does not exist."

        valid_extensions = [".qgs", ".qgz"]
        file_ext = os.path.splitext(path.lower())[1]

        if file_ext not in valid_extensions:
            _logger.error(f"Invalid project file extension: {file_ext}")
            return f"**Error:** Invalid file extension '{file_ext}'. Expected '.qgs' or '.qgz' file."

        if not _confirm(
            "Delete Project File",
            f"Do you really want to permanently delete the project file?\n\n{path}\n\n"
            "This can't be undone.",
        ):
            _logger.info(f"Deleting project file '{path}' cancelled by the user")
            return f"**Cancelled:** The user chose to keep the project file **{path}**."

        os.remove(path)
        _logger.info(f"Successfully deleted project file: {path}")
        return f"**Success:** Project file '{path}' has been deleted."
    except Exception as e:
        _logger.error(f"Error deleting project: {str(e)}", exc_info=True)
        return f"**Error:** deleting project: {str(e)}"


# Export tools for easy import
__all__ = [
    "add_layer_to_qgis",
    "list_qgis_layers",
    "get_layer_columns",
    "zoom_to_layer",
    "zoom_to_place",
    "remove_layer",
    "create_new_qgis_project",
    "save_qgis_project",
    "save_layer",
    "load_qgis_project",
    "delete_existing_project",
]
