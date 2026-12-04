from .io import (
    add_layer_to_qgis,
    list_qgis_layers,
    get_layer_columns,
    zoom_to_layer,
    zoom_to_place,
    remove_layer,
    create_new_qgis_project,
    load_qgis_project,
    delete_existing_project,
    save_qgis_project,
    save_layer,
)
from .commons import now_utc
from .filters import (
    select_by_expression,
    select_by_location,
    calculate,
    zoom_to_selection,
    clear_selection,
)
from .analysis import raster_statistics, raster_value_at
from .web_data import add_stac_data, add_admin_boundaries

# Geoprocessing tools are driven by the processing workflow
# (agents/geoprocessing_flow.py), not offered to the LLM via TOOLS
from .geoprocessing import (
    execute_processing,
    get_algorithm_parameters,
    find_processing_algorithm,
    )

# Aggregate all tools for easy import
TOOLS = {
    t.name: t
    for t in [
        # Common tools
        now_utc,
        # Data I/O tools
        add_layer_to_qgis,
        list_qgis_layers,
        get_layer_columns,
        zoom_to_layer,
        zoom_to_place,
        remove_layer,
        save_layer,
        create_new_qgis_project,
        load_qgis_project,
        save_qgis_project,
        delete_existing_project,
        # Data from the web (basemaps and web services: add_layer_to_qgis)
        add_stac_data,
        add_admin_boundaries,
        # Filtering & Selection
        select_by_expression,
        select_by_location,
        calculate,
        zoom_to_selection,
        clear_selection,
        # Raster values
        raster_statistics,
        raster_value_at,
    ]
}
