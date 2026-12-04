# -*- coding: utf-8 -*-
"""Saving layers, raster values and data from the web (tools/io.py save_layer,
tools/analysis.py, tools/web_data.py).

Offline: web replies are scripted. Set GEOAGENT_NETWORK_TESTS=1 to also run
a few requests against the real services.
"""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import _bootstrap
import processing
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsMapSettings,
    QgsPointXY,
    QgsProject,
    QgsProviderRegistry,
    QgsRasterLayer,
    QgsRectangle,
    QgsSettings,
)

import geo_agent.tools.io as io_tools
import geo_agent.tools.web_data as web_data
from geo_agent.tools.analysis import raster_statistics, raster_value_at
from geo_agent.utils import canvas_refresh
from geo_agent.utils.canvas_refresh import MainThreadRunner, set_main_runner, set_qgis_interface
from test_io import place

NETWORK = os.environ.get("GEOAGENT_NETWORK_TESTS") == "1"


class FakeCanvas:
    def __init__(self, extent, crs="EPSG:32644"):
        self._extent, self._crs = extent, crs

    def extent(self):
        return self._extent

    def mapSettings(self):
        settings = QgsMapSettings()
        settings.setDestinationCrs(QgsCoordinateReferenceSystem(self._crs))
        return settings


class FakeIface:
    def __init__(self, extent=None, crs="EPSG:32644"):
        self.canvas = FakeCanvas(extent or QgsRectangle(), crs)

    def mapCanvas(self):
        return self.canvas

    def mainWindow(self):
        return None


class ToolTestBase(unittest.TestCase):
    def setUp(self):
        self.previous = (canvas_refresh._global_main_runner, canvas_refresh.get_qgis_interface())
        set_main_runner(MainThreadRunner())
        self.rivers, self.dem = _bootstrap.reset_project()
        self.folder = tempfile.mkdtemp(prefix="geoagent-test-data-tools-")

    def tearDown(self):
        set_main_runner(self.previous[0])
        set_qgis_interface(self.previous[1])
        QgsProject.instance().removeAllMapLayers()
        shutil.rmtree(self.folder, ignore_errors=True)


class SaveLayerTest(ToolTestBase):
    def test_temporary_result_is_saved_and_kept(self):
        buffered = processing.run(
            "native:buffer", {"INPUT": self.rivers, "DISTANCE": 50, "OUTPUT": "TEMPORARY_OUTPUT"}
        )["OUTPUT"]
        buffered.setName("Buffered")
        QgsProject.instance().addMapLayer(buffered)
        target = os.path.join(self.folder, "out", "buffers.gpkg")
        reply = io_tools.save_layer.invoke({"layer_name": "Buffered", "path": target})
        self.assertTrue(reply.startswith("**Success:**"), reply)
        self.assertTrue(os.path.exists(target))
        # The same layer (style, place) now reads from the file
        self.assertEqual(buffered.providerType(), "ogr")
        self.assertIn("buffers.gpkg", buffered.source())
        self.assertEqual(buffered.featureCount(), self.rivers.featureCount())
        self.assertIn("kept after QGIS closes", reply)

    def test_existing_file_is_only_replaced_with_a_yes(self):
        target = os.path.join(self.folder, "rivers.geojson")
        with open(target, "w") as f:
            f.write("{}")
        with mock.patch.object(io_tools, "_confirm", return_value=False):
            reply = io_tools.save_layer.invoke({"layer_name": "rivers", "path": target})
        self.assertTrue(reply.startswith("**Cancelled:**"), reply)
        with open(target) as f:
            self.assertEqual(f.read(), "{}")
        with mock.patch.object(io_tools, "_confirm", return_value=True):
            reply = io_tools.save_layer.invoke({"layer_name": "rivers", "path": target})
        self.assertTrue(reply.startswith("**Success:**"), reply)

    def test_raster_is_saved_as_geotiff(self):
        target = os.path.join(self.folder, "dem_copy.tif")
        reply = io_tools.save_layer.invoke({"layer_name": "DEM", "path": target})
        self.assertTrue(reply.startswith("**Success:**"), reply)
        self.assertTrue(QgsRasterLayer(target, "copy").isValid())

    def test_web_layers_cannot_be_saved(self):
        QgsProject.instance().addMapLayer(QgsRasterLayer(web_data._xyz_uri("https://t.example/{z}/{x}/{y}.png"), "tiles", "wms"))
        reply = io_tools.save_layer.invoke({"layer_name": "tiles", "path": os.path.join(self.folder, "t.tif")})
        self.assertTrue(reply.startswith("**Error:**"), reply)

    def test_saving_the_project_warns_about_temporary_layers(self):
        _bootstrap.memory_layer("Point?crs=EPSG:4326", "scratch", [([], "POINT(1 1)")])
        reply = io_tools.save_qgis_project.invoke({"path": os.path.join(self.folder, "p.qgz")})
        self.assertIn("scratch", reply)
        self.assertIn("save_layer", reply)


class RasterToolsTest(ToolTestBase):
    def test_statistics_match_qgis(self):
        reply = raster_statistics.invoke({"layer_name": "DEM"})
        stats = self.dem.dataProvider().bandStatistics(1)
        self.assertIn(f"minimum {stats.minimumValue:.6g}", reply)
        self.assertIn(f"maximum {stats.maximumValue:.6g}", reply)
        self.assertIn(f"mean {stats.mean:.6g}", reply)

    def test_statistics_of_the_current_view(self):
        extent = self.dem.extent()
        quarter = QgsRectangle(extent.xMinimum(), extent.yMinimum(), extent.center().x(), extent.center().y())
        set_qgis_interface(FakeIface(quarter, self.dem.crs().authid()))
        reply = raster_statistics.invoke({"layer_name": "DEM", "current_view_only": True})
        self.assertIn("current map view", reply)
        whole = self.dem.dataProvider().bandStatistics(1)
        count = int(reply.split(" over ")[-1].split(" cells")[0].replace(",", "").split()[-1])
        self.assertLess(count, whole.elementCount)

    def test_missing_band(self):
        reply = raster_statistics.invoke({"layer_name": "DEM", "band": 4})
        self.assertTrue(reply.startswith("**Error:**"), reply)

    def test_value_at_a_point(self):
        center = self.dem.extent().center()
        expected, _ = self.dem.dataProvider().sample(center, 1)
        reply = raster_value_at.invoke(
            {"layer_name": "DEM", "x": center.x(), "y": center.y(), "crs": self.dem.crs().authid()}
        )
        self.assertIn(f"band 1: {expected:.6g}", reply)

    def test_value_at_a_place(self):
        from qgis.core import QgsCoordinateTransform

        center = self.dem.extent().center()
        lonlat = QgsCoordinateTransform(
            self.dem.crs(), QgsCoordinateReferenceSystem("EPSG:4326"), QgsProject.instance()
        ).transform(center)
        with mock.patch.object(io_tools, "_geocode", return_value=[place("Somewhere", lonlat.x(), lonlat.y())]):
            reply = raster_value_at.invoke({"layer_name": "DEM", "place": "somewhere"})
        self.assertIn("band 1:", reply)

    def test_outside_the_raster(self):
        reply = raster_value_at.invoke({"layer_name": "DEM", "x": 0, "y": 0})
        self.assertTrue(reply.startswith("**Error:**"), reply)


class BasemapTest(ToolTestBase):
    def setUp(self):
        super().setUp()
        settings = QgsSettings()
        self.key = "connections/xyz/items/Test Tiles/"
        settings.setValue(self.key + "url", "https://tiles.example.org/{z}/{x}/{y}.png")
        settings.setValue(self.key + "zmax", "17")

    def tearDown(self):
        QgsSettings().remove("connections/xyz/items/Test Tiles")
        super().tearDown()

    def add(self, **args):
        return io_tools.add_layer_to_qgis.invoke(args)

    def test_saved_connection_is_added_at_the_bottom(self):
        reply = self.add(path_or_url="test tiles")
        self.assertTrue(reply.startswith("**Success:**"), reply)
        root = QgsProject.instance().layerTreeRoot()
        bottom = root.children()[-1].layer()
        self.assertEqual(bottom.name(), "Test Tiles")
        self.assertIn("zmax=17", bottom.source())
        self.assertIn("type=xyz", bottom.source())

    def test_any_tile_url(self):
        reply = self.add(path_or_url="https://other.example/{z}/{x}/{y}.jpg", layer_name="Other")
        self.assertTrue(reply.startswith("**Success:**"), reply)
        self.assertTrue(QgsProject.instance().mapLayersByName("Other"))

    def test_unknown_name_lists_the_saved_connections(self):
        reply = self.add(path_or_url="nothing like this")
        self.assertTrue(reply.startswith("**Error:**"), reply)
        self.assertIn("Test Tiles", reply)

    def test_files_are_not_taken_for_tiles(self):
        reply = self.add(path_or_url=_bootstrap.RIVERS_PATH, layer_name="rivers again")
        self.assertTrue(reply.startswith("**Success:**"), reply)
        self.assertEqual(QgsProject.instance().mapLayersByName("rivers again")[0].providerType(), "ogr")


class FakeRegistry:
    """querySublayers answered from a local file instead of a web service."""

    def __init__(self, path):
        self.path = path

    def instance(self):
        return self

    def querySublayers(self, source):
        return QgsProviderRegistry.instance().querySublayers(self.path)


class WebServiceTest(ToolTestBase):
    def setUp(self):
        super().setUp()
        self.gpkg = os.path.join(self.folder, "service.gpkg")
        points = _bootstrap.memory_layer("Point?crs=EPSG:4326", "lakes", [([], "POINT(1 1)")])
        processing.run("native:package", {"LAYERS": [self.rivers, points], "OUTPUT": self.gpkg})
        self.fake = mock.patch.object(web_data, "QgsProviderRegistry", FakeRegistry(self.gpkg))

    def add(self, **args):
        return io_tools.add_layer_to_qgis.invoke(args)

    def test_without_a_service_layer_the_layers_are_listed(self):
        with self.fake:
            reply = self.add(path_or_url="https://example.org/wfs", service="WFS")
        self.assertIn("- rivers", reply)
        self.assertIn("- lakes", reply)
        self.assertIn("service_layer", reply)

    def test_a_listed_layer_is_added(self):
        with self.fake:
            reply = self.add(path_or_url="https://example.org/wfs", service="wfs", service_layer="Lakes")
        self.assertTrue(reply.startswith("**Success:**"), reply)
        self.assertTrue(QgsProject.instance().mapLayersByName("lakes"))

    def test_unknown_service_type(self):
        reply = self.add(path_or_url="https://example.org", service="FTP")
        self.assertIn("WMS, WMTS, WFS, OGC API Features", reply)


class StacTest(ToolTestBase):
    def search_reply(self):
        return {"features": [
            {"id": "S2_A", "properties": {"datetime": "2026-11-30T05:11:02Z", "eo:cloud_cover": 0.4},
             "assets": {"visual": {"href": "https://x/TCI.tif", "type": "image/tiff; application=geotiff"},
                        "metadata": {"href": "https://x/meta.xml", "type": "application/xml"}}},
        ]}

    def stac(self, reply, **args):
        with mock.patch.object(web_data, "fetch_json", return_value=reply) as fetch:
            result = web_data.add_stac_data.invoke(args)
        return result, fetch

    def test_without_an_asset_the_items_are_listed(self):
        set_qgis_interface(FakeIface(QgsRectangle(85.2, 27.6, 85.4, 27.8), "EPSG:4326"))
        reply, fetch = self.stac(
            self.search_reply(), collection="sentinel-2-l2a", start_date="2026-11-01", max_cloud_cover=10
        )
        url, body = fetch.call_args.args
        self.assertTrue(url.endswith("/search"))
        self.assertEqual(body["bbox"], [85.2, 27.6, 85.4, 27.8])
        self.assertEqual(body["datetime"], "2026-11-01T00:00:00Z/..")
        self.assertEqual(body["query"], {"eo:cloud_cover": {"lte": 10.0}})
        self.assertEqual(body["sortby"][0]["direction"], "desc")
        self.assertIn("S2_A | 2026-11-30 | cloud 0%", reply)
        self.assertIn("visual", reply)
        self.assertNotIn("metadata", reply)  # only image assets
        self.assertEqual(QgsProject.instance().mapLayersByName("sentinel-2-l2a visual"), [])  # nothing added

    def test_with_an_asset_the_newest_item_is_added(self):
        set_qgis_interface(FakeIface(QgsRectangle(85.2, 27.6, 85.4, 27.8), "EPSG:4326"))
        found = {"features": [{"id": "tile1", "properties": {}, "assets": {"data": {"href": _bootstrap.DEM_PATH}}}]}
        reply, fetch = self.stac(found, collection="cop-dem-glo-30", asset="data")
        self.assertEqual(fetch.call_args.args[1]["limit"], 1)
        self.assertTrue(reply.startswith("**Success:**"), reply)
        self.assertTrue(QgsProject.instance().mapLayersByName("cop-dem-glo-30 tile1 data"))

    def test_chosen_items_are_mosaicked(self):
        set_qgis_interface(FakeIface(QgsRectangle(85.2, 27.6, 85.4, 27.8), "EPSG:4326"))
        tile = {"properties": {}, "assets": {"data": {"href": _bootstrap.DEM_PATH}}}
        found = {"features": [dict(tile, id="tile1"), dict(tile, id="tile2")]}
        reply, fetch = self.stac(found, collection="cop-dem-glo-30", asset="data", item_ids=["tile1", "tile2"])
        self.assertEqual(fetch.call_args.args[1]["ids"], ["tile1", "tile2"])
        self.assertTrue(reply.startswith("**Success:**"), reply)
        layer = QgsProject.instance().mapLayersByName("cop-dem-glo-30 data (2 items)")[0]
        self.assertTrue(layer.source().endswith(".vrt"))

    def test_missing_asset_lists_the_others(self):
        set_qgis_interface(FakeIface(QgsRectangle(85.2, 27.6, 85.4, 27.8), "EPSG:4326"))
        reply, _ = self.stac(self.search_reply(), collection="c", asset="nir")
        self.assertTrue(reply.startswith("**Error:**"), reply)
        self.assertIn("visual", reply)

    def test_public_s3_links_are_streamed_over_https(self):
        path = web_data._gdal_path("s3://copernicus-dem-30m/a/b.tif")
        self.assertTrue(path.startswith("/vsicurl?list_dir=no&url=https%3A%2F%2Fcopernicus-dem-30m.s3.amazonaws.com"))


class AdminBoundariesTest(ToolTestBase):
    def test_boundaries_are_added_with_their_license(self):
        meta = {"boundaryName": "Testland", "boundaryLicense": "CC BY 4.0", "boundarySource": "Survey",
                "simplifiedGeometryGeoJSON": "https://example.org/b.geojson"}
        geojson = json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"shapeName": "North"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
        ]}).encode()
        with mock.patch.object(web_data, "fetch_json", return_value=meta) as fetch_json, \
                mock.patch.object(web_data, "fetch", return_value=geojson):
            reply = web_data.add_admin_boundaries.invoke({"country": "tst", "level": 1})
        self.assertTrue(fetch_json.call_args.args[0].endswith("/TST/ADM1/"))
        self.assertTrue(reply.startswith("**Success:**"), reply)
        self.assertIn("CC BY 4.0", reply)
        layer = QgsProject.instance().mapLayersByName("Testland ADM1")[0]
        self.assertEqual(layer.featureCount(), 1)
        self.assertIn("CC BY 4.0", layer.metadata().rights()[0])

    def test_country_must_be_an_iso_code(self):
        reply = web_data.add_admin_boundaries.invoke({"country": "Nepal"})
        self.assertTrue(reply.startswith("**Error:**"), reply)


@unittest.skipUnless(NETWORK, "set GEOAGENT_NETWORK_TESTS=1 to run requests against real services")
class LiveServicesTest(ToolTestBase):
    def test_wfs_layers_are_listed(self):
        reply = io_tools.add_layer_to_qgis.invoke(
            {"path_or_url": "https://demo.mapserver.org/cgi-bin/wfs", "service": "WFS"}
        )
        self.assertIn("ms:cities", reply)

    def test_ogc_api_features_layer_is_added(self):
        reply = io_tools.add_layer_to_qgis.invoke({
            "path_or_url": "https://demo.pygeoapi.io/master", "service": "OGC API Features", "service_layer": "lakes",
        })
        self.assertTrue(reply.startswith("**Success:**"), reply)

    def test_sentinel2_listing_and_dem_mosaic(self):
        set_qgis_interface(FakeIface(QgsRectangle(85.2, 27.6, 85.4, 27.8), "EPSG:4326"))
        reply = web_data.add_stac_data.invoke({"collection": "sentinel-2-l2a", "max_cloud_cover": 20})
        self.assertIn("visual", reply)
        reply = web_data.add_stac_data.invoke(
            {"collection": "cop-dem-glo-30", "asset": "data", "max_items": 10, "bbox": "84.9,27.5,85.1,28.1"}
        )
        self.assertTrue(reply.startswith("**Success:**"), reply)
        self.assertIn("items)**", reply)  # the tiles were joined into one layer

    def test_geoboundaries(self):
        reply = web_data.add_admin_boundaries.invoke({"country": "NPL", "level": 1})
        self.assertTrue(reply.startswith("**Success:**"), reply)
        self.assertEqual(QgsProject.instance().mapLayersByName("Nepal ADM1")[0].featureCount(), 7)


if __name__ == "__main__":
    unittest.main()
