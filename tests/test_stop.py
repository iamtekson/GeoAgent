# -*- coding: utf-8 -*-
"""Stopping a running request (utils/cancellation.py, the Stop button)."""
import asyncio
import unittest
from unittest import mock

import _bootstrap
from fake_llm import SUMMARY, FakeLLM, decomposition, params, selection, task
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from qgis.core import QgsProject

from geo_agent.agents import graph as graph_module
from geo_agent.agents.graph import build_unified_graph, invoke_app_async
from geo_agent.tools.geoprocessing import run_algorithm
from geo_agent.utils import canvas_refresh, cancellation
from geo_agent.utils.cancellation import CancelCallback, RunCancelled
from geo_agent.utils.canvas_refresh import MainThreadRunner, set_main_runner
from test_main_thread import in_worker_thread


def invoke(app, thread_id, messages):
    """Run *app* as the worker does (async, with the Stop callback)."""
    return in_worker_thread(
        lambda: asyncio.run(invoke_app_async(app, thread_id, messages, callbacks=[CancelCallback()]))
    )


class StopTest(unittest.TestCase):
    def setUp(self):
        self.previous_runner = canvas_refresh._global_main_runner
        set_main_runner(MainThreadRunner())
        _bootstrap.reset_project()
        cancellation.reset()

    def tearDown(self):
        cancellation.reset()
        set_main_runner(self.previous_runner)

    def test_algorithm_is_cancelled(self):
        cancellation.request_stop()
        with self.assertRaises(RunCancelled):
            run_algorithm("native:buffer", {"INPUT": "rivers", "DISTANCE": 10, "OUTPUT": "TEMPORARY_OUTPUT"})

    def test_algorithm_runs_without_stop(self):
        result = run_algorithm("native:buffer", {"INPUT": "rivers", "DISTANCE": 10, "OUTPUT": "TEMPORARY_OUTPUT"})
        self.assertGreater(result["OUTPUT"].featureCount(), 0)

    def test_processing_run_stops_before_the_next_step(self):
        def gather_then_stop(_messages):
            cancellation.request_stop()  # pressed while parameters are filled in
            return params(INPUT="rivers", DISTANCE=10)

        llm = FakeLLM({
            "TaskDecomposition": [decomposition(
                task(1, "Buffer rivers", "buffer", ["buffer"], geo=True),
                task(2, "Buffer again", "buffer", ["buffer"], [1], geo=True),
            )],
            "AlgorithmSelection": [selection("native:buffer")] * 2,
            "ParameterGathering": [gather_then_stop, params(INPUT="task_1_output", DISTANCE=10)],
        })
        layers_before = len(QgsProject.instance().mapLayers())
        app = build_unified_graph(llm, mode="processing")
        result, error = invoke(app, "stop-processing", [HumanMessage(content="buffer twice")])
        self.assertIsNone(result)
        self.assertIsInstance(error, RunCancelled)
        # Nothing ran after the stop: no buffer, no second task, no summary
        self.assertEqual(len(QgsProject.instance().mapLayers()), layers_before)
        self.assertEqual(llm.count("ParameterGathering"), 1)
        self.assertEqual(llm.count("invoke"), 0)

    def test_general_mode_history_stays_valid_after_a_stop(self):
        ran = []

        @tool
        def fake_list_layers() -> str:
            """List layers."""
            ran.append(True)
            return "rivers, DEM"

        class StopsAfterToolCall(FakeLLM):
            def _generate(self, messages, stop=None, run_manager=None, structured_output=None, **kwargs):
                result = super()._generate(messages, stop, run_manager, structured_output, **kwargs)
                if len(self.calls) == 1:
                    cancellation.request_stop()  # pressed while the model was answering
                return result

        calls = [{"name": "fake_list_layers", "args": {}, "id": "call_1"}]
        llm = StopsAfterToolCall({}, tool_calls=[calls])
        with mock.patch.dict(graph_module.TOOLS, {"fake_list_layers": fake_list_layers}, clear=True):
            app = build_unified_graph(llm, mode="general")
            _, error = invoke(app, "stop-general", [SystemMessage(content="sys"), HumanMessage(content="layers?")])
            self.assertIsInstance(error, RunCancelled)
            self.assertEqual(ran, [])  # the tool call never ran

            cancellation.reset()
            reply, error = invoke(app, "stop-general", [HumanMessage(content="hello again")])
        self.assertIsNone(error)
        self.assertEqual(reply.content, SUMMARY)
        self.assertEqual(ran, [])  # not run on the next message either
        # Whatever the stop kept, every tool call sent has its result
        sent = llm.calls[-1][1]
        answered = {m.tool_call_id for m in sent if isinstance(m, ToolMessage)}
        for message in sent:
            for call in getattr(message, "tool_calls", None) or []:
                self.assertIn(call["id"], answered)
        self.assertEqual(sent[-1].content, "hello again")

    def test_unanswered_tool_calls_get_a_result(self):
        # A stop between the model's tool calls and running them
        history = [
            SystemMessage(content="sys"),
            HumanMessage(content="layers?"),
            AIMessage(content="", tool_calls=[
                {"name": "a", "args": {}, "id": "1"},
                {"name": "b", "args": {}, "id": "2"},
            ]),
            HumanMessage(content="hello again"),
        ]
        fixed = graph_module._answer_open_tool_calls(history)
        self.assertEqual(
            [type(m).__name__ for m in fixed],
            ["SystemMessage", "HumanMessage", "AIMessage", "ToolMessage", "ToolMessage", "HumanMessage"],
        )
        self.assertEqual([m.tool_call_id for m in fixed[3:5]], ["1", "2"])
        # A complete history is left as it is
        self.assertEqual(graph_module._answer_open_tool_calls(fixed), fixed)


if __name__ == "__main__":
    unittest.main()
