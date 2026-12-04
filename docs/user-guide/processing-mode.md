# Processing mode

Processing mode runs QGIS processing algorithms from a plain-language request: one operation, or a whole chain. Choose it with the **Processing** button in the Chat tab.

```text
Create a 500 m buffer around the cities layer
Clip the roads layer by the study area
Dissolve the parcels by the district field
Add C:\data\demo.shp, create a 5 km buffer for each shape, and clip raster.tif with the buffered layer
```

## What happens when you send a request

1. **Split into tasks.** The request becomes an ordered list of tasks, each marked as either a geoprocessing step or something else (loading a layer, answering a question).
2. **Find an algorithm.** For each geoprocessing task, GeoAgent searches every algorithm in the Processing Toolbox (native, GDAL, GRASS, and any other installed provider) and picks the best match.
3. **Fill in the parameters.** The model maps your wording onto the algorithm's parameters, converting units ("5 km" becomes 5000 m; see [distances](#distances-and-coordinate-systems)) and following the algorithm's own help text, for example when a threshold is counted in cells rather than map units. Only the main parameters are filled; advanced ones keep their defaults unless you ask for them. When an algorithm needs column names, the model sees every layer's columns with some of their values. It uses a column only when it clearly is the one you meant, and the reply says which. If several could be meant, the run stops and asks you.
4. **Fix small slips.** Before running, GeoAgent corrects common mistakes: a near-miss layer name ("River" for `rivers`), an option given by its label ("Flat" instead of its number), a parameter name in the wrong case. Values QGIS already accepts are never changed.
5. **Check, then run.** QGIS checks the parameters before anything runs, and GeoAgent checks that every column named exists. A rejected value goes back to the model with what's valid (the layer's columns, the option list), so it can correct it. The algorithm then executes, and its outputs are added to your project.
6. **Retry on failure.** If a task fails, GeoAgent works out why and tries again, up to two times. If only a parameter value was wrong, it keeps the algorithm and fixes the parameters. Otherwise it picks a different algorithm.
7. **Pass results on.** Each task's output is handed to the tasks that depend on it, so "buffer the rivers, then clip the DEM with the buffer" clips with the buffer that was just made.
8. **Summarize.** The reply says what was done and where the results are. When you asked for a number, it gives it: algorithms' statistics (such as *Raster layer statistics*), the feature count of each result, and the rows of small result tables (a total per district, for example). Under the reply are links to [open the run as a model](model-export.md).

If a task still fails after the retries, the remaining tasks don't run, and the reply explains what went wrong.

While a request runs, the **Send** button reads **Stop**. Pressing it cancels a running algorithm at once; otherwise the run stops before its next step, once the model's current answer arrives. Finished steps keep their results.

## Distances and coordinate systems

QGIS measures an algorithm's distances in the units of the layer's coordinate system. GeoAgent takes your distances in meters and makes them mean that, whatever the layer:

- **Layer in meters:** used as given.
- **Layer in feet or another unit:** converted (100 m becomes 328.08 ft).
- **Layer in degrees** (such as EPSG:4326, the system of GPS data and OpenStreetMap downloads): 500 m isn't a fixed number of degrees, so GeoAgent first reprojects the layer to the UTM zone of its data, as a step of its own, and runs the algorithm on that copy. The result is in that UTM zone. The reprojected layer is added to your project, the reply says so, and the step is part of the [exported model](model-export.md).

To use degrees on purpose, say so ("buffer by 0.01 degrees").

## Filtering before processing

To process only some features, say so in the request:

```text
Buffer the rivers with stream order above 3 by 200 m
Compute the total length of motorways in each district
```

The filter becomes its own step: the matching features are extracted into a new layer (QGIS's *Extract by expression*), and the next step uses that layer. It also appears as a step when you [export the run as a model](model-export.md).

- Text comparisons ignore case: "motorway" matches `Motorway`.
- If a step's result has no features (for example, a filter that matched nothing), the steps that use it don't run, and the reply says so.

Processing algorithms ignore selections. If a request selects features in one step and a later step uses them, the selected features are first saved as a new layer (QGIS's *Save selected features*), and the reply says so.

## Writing good requests

- **"The current extent" works:** the model knows the map view, so an extent parameter or a clip to the visible area uses it.
- **Name your layers and give units:** "buffer **cities** by **500 m**", not "make a buffer".
- **Refer to earlier steps naturally:** "...and clip the roads with **that buffer**".
- **Use file paths** for data that isn't loaded yet; they work as inputs directly.
- **One request, one analysis.** Each processing request stands alone and doesn't use earlier chat messages, so name the layers you mean, including results of earlier requests, which stay in your project.

## Result layers

Results are added to your project under the names the algorithms give them, such as `Buffered` or `Result - slope`. If a layer with that name already exists, a number is added (`Buffered (2)`), so a result is never confused with an older one.

Results are temporary: QGIS keeps them until it closes. To keep one, end the request with "and save it to C:\results\buffers.gpkg", or ask for it in [General mode](general-mode.md#temporary-layers).
