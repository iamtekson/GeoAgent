# General mode

General mode is a conversation with an assistant that can act on your QGIS project. Use it for questions, data exploration, selections and layer management. It's the default mode; choose it with the **General** button in the Chat tab.

```text
Add C:\data\cities.shp
Load all the layers from C:\data\project
Add an OpenStreetMap basemap
Add the districts of Nepal
Add a recent cloud-free Sentinel-2 image of this area
What columns does the cities layer have?
Select cities with population greater than 100000
Select the people with kshetri in their name
Which parcels are inside the city of Pokhara?
Select the schools within 2 km of the hospitals
How many schools are there?
What is the highest elevation in the DEM?
What is the elevation of Pokhara?
Save the Buffered layer to C:\results\buffers.gpkg
Zoom to Kathmandu, Nepal
What is the difference between a buffer and a dissolve?
```

## What it can do

The assistant decides when to use these tools:

| Area | Tool | Notes |
| --- | --- | --- |
| Layers | Add a layer | From a file, a folder or a URL. QGIS detects the format (vector, raster, mesh, point cloud). For a folder, every layer the QGIS Browser shows in it is added (optionally including subfolders). Every layer of a multi-layer file such as a GeoPackage is added, or one with `file.gpkg\|layername=roads`. |
| | List layers | Name, type, coordinate system, feature count and visibility. |
| | Show a layer's columns | Column names and types, with some values of each column (or its range for numbers and dates). |
| | Save a layer | To a file; the extension sets the format (`.gpkg`, `.shp`, `.geojson`, `.tif`, ...). A temporary layer, such as a processing result, then reads from the saved file, so it's kept after QGIS closes. Asks before replacing a file. |
| | Zoom to a layer | |
| | Zoom to a place | By name ("zoom to Kathmandu, Nepal"), no layer needed. The reply gives the place's coordinates. Uses OpenStreetMap's Nominatim search, like QGIS's locator bar. |
| | Remove a layer | Always asks you to confirm first. |
| Data from the web | Basemap | A background map at the bottom of the layer list: one of the XYZ tile connections saved in QGIS (**Browser ▸ XYZ Tiles**, such as OpenStreetMap), or any XYZ tile URL. |
| | Web service layer | A layer of a WMS or WMTS (map images), WFS or OGC API Features (vector features) service. Without a layer name, the assistant lists the service's layers to pick from. |
| | Satellite imagery and elevation | Searches a STAC catalog for the current map view, newest first, optionally by date and cloud cover, then adds the images you choose. The default catalog, [Earth Search](https://element84.com/earth-search/), is free AWS open data: Sentinel-2, Landsat, the Copernicus 30 m DEM and more. Images stream from the web: only the part you look at is downloaded. Tiles of the same coordinate system are joined into one layer. |
| | Administrative boundaries | A country's outline, states or provinces, districts and finer units, from [geoBoundaries](https://www.geoboundaries.org) (open data). The reply and the layer's metadata give the source and license. |
| Selection | Select by expression | QGIS's *Select by Expression*: any condition QGIS can express. |
| | Select by location | QGIS's *Select by Location*, or *Select within Distance* when you give a distance. Can use only the selected features of the other layer. Distances are in meters, also for layers in degrees. |
| | Calculate | Counts, totals, averages and extremes over a layer or its selection, with QGIS aggregate expressions. |
| | Zoom to selection, clear selection | |
| Raster values | Raster statistics | Minimum, maximum, mean, standard deviation and sum of a band, for the whole raster or the current map view. |
| | Value at a location | The value of each band at coordinates or at a place name ("the elevation of Pokhara"). |
| Projects | Create, load, save, delete a project | `.qgs` or `.qgz` files. Creating or loading a project asks first when unsaved changes or temporary layers would be lost. Deleting a project file always asks. Saving names any temporary layers the project file doesn't keep. |

Layer names don't have to be exact: "stream network of nepal" finds a layer named `stream_network_nepal`.

The web tools need internet. They send what they need to the service: the place name, the map extent you search, the service URL. They use QGIS's network settings (**Settings ▸ Options ▸ Network**), so a proxy set there applies.

## Temporary layers

Processing results and downloaded data are temporary: QGIS keeps them only until it closes, even if you save the project. Ask the assistant to save a layer ("save the Buffered layer to C:\results\buffers.gpkg") to keep it.

## The map view

The assistant always knows what your map shows: its coordinate system, scale and extent, in map units and in longitude/latitude. So "the current extent", "this map" or "here" work without telling it where you are looking. This is read fresh for every step, so it stays right after a zoom. It's sent to the model provider like the rest of the request, but isn't saved in the chat.

## How filtering works

The assistant turns your request into a QGIS expression, and QGIS's own tools run it. "Select people with kshetri in their name" becomes `"name" ILIKE '%kshetri%'`, which also matches `Kshetri` and `KSHETRI`.

Your words don't have to match the column names. The assistant looks at the layer's columns and their values first, then:

- **One column clearly fits:** it uses that column and tells you which, for example `dim` for "diameter".
- **Several columns could fit:** it asks you which one you mean.

QGIS checks every expression before it runs. If a column doesn't exist, the assistant gets the layer's real columns and values back and can correct itself. When nothing matches, the reply shows the values of the columns used, so a misspelling is easy to spot.

Each selection reply gives the number of selected features and lists the first few, so "which" and "where" questions get a real answer.

## Geoprocessing

General mode doesn't run processing algorithms (buffer, clip, dissolve, zonal statistics, ...). If you ask for one, the assistant explains how it's done and reminds you to switch to [Processing mode](processing-mode.md).

## Stopping a request

While a request runs, the **Send** button reads **Stop**. Pressing it stops the request: a running algorithm is cancelled at once; otherwise the request stops as soon as the model's current answer arrives. Steps that had already finished keep their results.

## Conversation memory

General mode remembers the conversation, so follow-up questions work ("now zoom to it"). In very long chats, only the most recent 20 messages are sent to the model. **Clear Chat** starts a fresh conversation.

## Step limit

Every step the assistant takes is a call to the model, and each call resends the conversation, so a request that keeps trying gets expensive. After 6 rounds of tool use in one request, the assistant answers with what it has and says what's missing. Ask it to continue, or split the request.
