# -*- coding: utf-8 -*-
"""Distances in meters whatever the layer's coordinate system
(utils/units.py, metric_distances in tools/geoprocessing.py, select_by_location)."""
import unittest

import _bootstrap
from fake_llm import FakeLLM, decomposition, params, selection, task
from langchain_core.messages import HumanMessage
from qgis.core import QgsCoordinateReferenceSystem, QgsDistanceArea, QgsProject, QgsRectangle

from geo_agent.agents.workflow import build_workflow_graph
from geo_agent.tools.filters import select_by_location
from geo_agent.tools.geoprocessing import metric_distances
from geo_agent.utils import canvas_refresh
from geo_agent.utils.canvas_refresh import MainThreadRunner, set_main_runner
from geo_agent.utils.model_export import build_model, collect_steps
from geo_agent.utils.units import crs_summary, local_metric_crs, meters_per_unit

# Kathmandu: UTM zone 45N (EPSG:32645). Points 0 m, ~800 m and ~3 km east
KATHMANDU = ["POINT(85.3 27.7)", "POINT(85.3081 27.7)", "POINT(85.3304 27.7)"]


def geographic_points(name="hospitals"):
    return _bootstrap.memory_layer(
        "Point?crs=EPSG:4326&field=name:string",
        name,
        [([f"p{i}"], wkt) for i, wkt in enumerate(KATHMANDU)],
    )


def layer(layer_id):
    return QgsProject.instance().mapLayer(layer_id)


class UnitsTest(unittest.TestCase):
    def test_meters_per_unit_uses_qgis_unit_names(self):
        self.assertEqual(meters_per_unit("meters"), 1.0)
        self.assertAlmostEqual(meters_per_unit("km"), 1000.0)
        self.assertAlmostEqual(meters_per_unit("feet"), 0.3048)
        self.assertIsNone(meters_per_unit("degrees"))
        # Anything QGIS doesn't know is the unit the model is asked for
        self.assertEqual(meters_per_unit(""), 1.0)

    def test_utm_zone_of_the_data(self):
        wgs84 = QgsCoordinateReferenceSystem("EPSG:4326")
        crs, _ = local_metric_crs(QgsRectangle(85.3, 27.7, 85.4, 27.8), wgs84)
        self.assertEqual(crs.authid(), "EPSG:32645")
        crs, _ = local_metric_crs(QgsRectangle(-43.3, -22.95, -43.1, -22.85), wgs84)  # Rio
        self.assertEqual(crs.authid(), "EPSG:32723")
        crs, _ = local_metric_crs(QgsRectangle(10, 85, 11, 86), wgs84)
        self.assertEqual(crs.authid(), "EPSG:32661")  # polar: UPS North
        self.assertEqual(local_metric_crs(QgsRectangle(), wgs84), (None, 0.0))

    def test_crs_summary(self):
        self.assertEqual(crs_summary(QgsCoordinateReferenceSystem("EPSG:4326")), "EPSG:4326, degrees")
        self.assertEqual(crs_summary(QgsCoordinateReferenceSystem()), "no coordinate system")


class MetricDistancesTest(unittest.TestCase):
    def setUp(self):
        self.previous_runner = canvas_refresh._global_main_runner
        set_main_runner(MainThreadRunner())
        _bootstrap.reset_project()

    def tearDown(self):
        set_main_runner(self.previous_runner)

    def test_layer_in_meters_is_left_alone(self):
        params, notes, steps = metric_distances("native:buffer", {"INPUT": "rivers", "DISTANCE": 500})
        self.assertEqual((params["INPUT"], params["DISTANCE"], notes, steps), ("rivers", 500, [], []))

    def test_layer_in_degrees_is_reprojected_to_its_utm_zone(self):
        points = geographic_points()
        reprojected = {}
        params, notes, steps = metric_distances(
            "native:buffer", {"INPUT": points.id(), "DISTANCE": 500, "OUTPUT": "TEMPORARY_OUTPUT"},
            reprojected=reprojected,
        )
        metric = layer(params["INPUT"])
        self.assertEqual(metric.crs().authid(), "EPSG:32645")
        self.assertEqual(metric.name(), "hospitals (EPSG:32645)")
        self.assertEqual(metric.featureCount(), 3)
        self.assertEqual(params["DISTANCE"], 500)
        self.assertIn("EPSG:32645", notes[0])
        self.assertEqual(steps[0]["algorithm"], "native:reprojectlayer")
        self.assertEqual(steps[0]["outputs"], {"OUTPUT": metric.id()})
        # A second distance step on the same layer reuses the reprojection
        again, _, more_steps = metric_distances(
            "native:buffer", {"INPUT": points.id(), "DISTANCE": 100}, reprojected=reprojected
        )
        self.assertEqual((again["INPUT"], more_steps), (metric.id(), []))

    def test_degrees_given_as_degrees_stay(self):
        points = geographic_points()
        params, notes, steps = metric_distances(
            "native:buffer", {"INPUT": points.id(), "DISTANCE": 0.01}, distance_unit="degrees"
        )
        self.assertEqual((params["INPUT"], params["DISTANCE"], notes, steps), (points.id(), 0.01, [], []))

    def test_kilometers_become_meters(self):
        params, _, _ = metric_distances("native:buffer", {"INPUT": "rivers", "DISTANCE": 2}, distance_unit="km")
        self.assertAlmostEqual(params["DISTANCE"], 2000)

    def test_projected_layer_in_feet_gets_feet(self):
        feet = _bootstrap.memory_layer(  # NAD83 / Texas Central (ftUS)
            "Point?crs=EPSG:2277", "wells", [([], "POINT(3100000 10070000)")]
        )
        params, notes, steps = metric_distances("native:buffer", {"INPUT": feet.id(), "DISTANCE": 100})
        self.assertAlmostEqual(params["DISTANCE"], 328.083, places=2)
        self.assertEqual(steps, [])
        self.assertIn("wells", notes[0])

    def test_buffer_of_500_m_is_500_m(self):
        points = geographic_points()
        params, _, _ = metric_distances(
            "native:buffer", {"INPUT": points.id(), "DISTANCE": 500, "OUTPUT": "TEMPORARY_OUTPUT"}
        )
        import processing

        buffers = processing.run("native:buffer", params)["OUTPUT"]
        area = next(buffers.getFeatures()).geometry().area()
        self.assertAlmostEqual(area / (3.14159 * 500 ** 2), 1.0, delta=0.02)


class ProcessingRunTest(unittest.TestCase):
    def setUp(self):
        self.previous_runner = canvas_refresh._global_main_runner
        set_main_runner(MainThreadRunner())
        _bootstrap.reset_project()
        self.points = geographic_points()

    def tearDown(self):
        set_main_runner(self.previous_runner)

    def run_buffer(self):
        llm = FakeLLM({
            "TaskDecomposition": [decomposition(task(1, "Buffer hospitals by 500 m", "buffer", ["buffer"], geo=True))],
            "AlgorithmSelection": [selection("native:buffer")],
            "ParameterGathering": [params(INPUT="hospitals", DISTANCE=500)],
        })
        app = build_workflow_graph(llm).compile()
        out = app.invoke({"messages": [HumanMessage(content="buffer hospitals 500 m")]}, {"recursion_limit": 100})
        return llm, out

    def test_buffer_on_a_layer_in_degrees_is_in_meters(self):
        llm, out = self.run_buffer()
        result = out["task_results"][1]
        self.assertTrue(result["success"], result)
        buffered = QgsProject.instance().mapLayersByName(result["output_layers"][0])[0]
        self.assertEqual(buffered.crs().authid(), "EPSG:32645")
        # 500 m around each point, measured on the ellipsoid
        measure = QgsDistanceArea()
        measure.setSourceCrs(buffered.crs(), QgsProject.instance().transformContext())
        measure.setEllipsoid("WGS84")
        area = measure.measureArea(next(buffered.getFeatures()).geometry())
        self.assertAlmostEqual(area / (3.14159 * 500 ** 2), 1.0, delta=0.02)
        # The user is told, and the summary hears about it
        self.assertTrue(any("EPSG:32645" in n for n in result["notes"]), result["notes"])
        self.assertIn("EPSG:32645", llm.prompts("invoke")[-1])

    def test_reprojection_is_a_step_of_the_exported_model(self):
        _, out = self.run_buffer()
        steps = collect_steps(out["task_results"])
        self.assertEqual([s["algorithm"] for s in steps], ["native:reprojectlayer", "native:buffer"])
        model = build_model(steps, "buffer hospitals 500 m")
        buffer_child = model.childAlgorithm("step_2")
        source = buffer_child.parameterSources()["INPUT"][0]
        self.assertEqual(source.outputChildId(), "step_1")  # wired to the reprojection

    def test_layer_listing_shows_units(self):
        llm, _ = self.run_buffer()
        decompose_prompt = llm.prompts("TaskDecomposition")[0]
        self.assertIn("hospitals (vector, Point, EPSG:4326, degrees)", decompose_prompt)
        gather_prompt = llm.prompts("ParameterGathering")[0]
        self.assertIn("EPSG:4326, degrees", gather_prompt)


class SelectWithinMetersTest(unittest.TestCase):
    def setUp(self):
        self.previous = (canvas_refresh._global_main_runner, canvas_refresh.get_qgis_interface())
        set_main_runner(MainThreadRunner())
        set_qgis_interface_none()
        _bootstrap.reset_project()
        self.points = geographic_points()
        self.center = _bootstrap.memory_layer("Point?crs=EPSG:4326", "center", [([], KATHMANDU[0])])

    def tearDown(self):
        set_main_runner(self.previous[0])
        canvas_refresh.set_qgis_interface(self.previous[1])

    def test_within_meters_on_a_layer_in_degrees(self):
        reply = select_by_location.invoke(dict(
            layer_name="hospitals", predicate="intersect", reference_layer_name="center", distance=1000,
        ))
        # 0 m and ~800 m away, not ~3 km
        self.assertEqual(sorted(f["name"] for f in self.points.getSelectedFeatures()), ["p0", "p1"])
        self.assertIn("within 1000 m", reply)
        self.assertIn("EPSG:32645", reply)

    def test_within_kilometers(self):
        select_by_location.invoke(dict(
            layer_name="hospitals", predicate="intersect", reference_layer_name="center",
            distance=5, distance_unit="kilometers",
        ))
        self.assertEqual(self.points.selectedFeatureCount(), 3)


def set_qgis_interface_none():
    canvas_refresh.set_qgis_interface(None)


if __name__ == "__main__":
    unittest.main()
