# GeoAgent tests

The tests run GeoAgent headless against a real QGIS install. Processing algorithms (buffer, clip, slope, ...) really execute on the bundled demo data; only the LLM is replaced by a scripted stand-in. That makes the suite offline, free, and deterministic: no API key, no Ollama server, no network. The full suite takes about 15 seconds.

## Requirements

- QGIS 3.x or 4.x installed (developed against QGIS 4.0.2), including the GDAL provider.
- GeoAgent's Python dependencies installed into **QGIS's** Python (plugin **Settings** tab → *Check / Install Dependencies*). `langchain-openai` is optional; without it one test is skipped.

The tests use a throw-away QGIS profile, so they never read or write your real QGIS settings, saved API keys, or GeoAgent log.

## Running the tests

Run from the plugin folder (the one containing `metadata.txt`) with the Python that ships with QGIS.

**Windows** (adjust the QGIS version in the path; for an OSGeo4W install use `C:\OSGeo4W\bin\python-qgis.bat`):

```powershell
# PowerShell needs the leading "&"; drop it in cmd.exe
& "C:\Program Files\QGIS 4.0.2\bin\python-qgis.bat" -m unittest discover -s tests -v
```

**Linux / macOS** (any Python that can `import qgis`):

```bash
QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -v
```

A passing run ends with:

```
Ran 197 tests in 20.9s

OK (skipped=4)
```

The 4 skipped tests send real requests to public web services (Earth Search, geoBoundaries, demo WFS and OGC API servers). To run them too, set `GEOAGENT_NETWORK_TESTS=1` first (PowerShell: `$env:GEOAGENT_NETWORK_TESTS = "1"`).

Log lines such as `GEO execute failed: Operator 'begins with' can be used only with string fields` or `GEO pre-flight check failed: ...` are expected: the retry tests make steps fail on purpose.

### Running part of the suite

```powershell
# One file
& "C:\Program Files\QGIS 4.0.2\bin\python-qgis.bat" -m unittest discover -s tests -p "test_workflow.py"

# One class or one test: run from inside tests/
cd tests
& "C:\Program Files\QGIS 4.0.2\bin\python-qgis.bat" -m unittest test_workflow.RetryTest
& "C:\Program Files\QGIS 4.0.2\bin\python-qgis.bat" -m unittest -v test_workflow.RetryTest.test_bad_parameter_retries_same_algorithm
```

## What is tested

### `test_parameters.py`: parameter handling (`tools/geoprocessing.py`)

| Test | Checks that |
| --- | --- |
| `NormalizeParametersTest.test_valid_values_pass_through_untouched` | values QGIS already accepts are never rewritten |
| `…test_near_miss_layer_name_resolves_to_layer_id` | `"River"` resolves to the `rivers` layer |
| `…test_raster_parameter_only_matches_raster_layers` | a raster parameter only fuzzy-matches raster layers |
| `…test_enum_label_becomes_index` | option labels (`"Flat"`, `"square"`) become indexes |
| `…test_parameter_name_case_is_fixed` | `"input"` becomes `"INPUT"` |
| `…test_output_label_resolves_to_layer_id` | `task_1_output` / `@task_1_output` resolve to that output's layer |
| `…test_output_name_is_pinned_to_this_runs_output` | a name shared by an old layer and this run's output picks the output |
| `…test_unresolvable_value_is_left_for_validation` | unknown names are left alone, not guessed |
| `…test_unknown_algorithm_returns_input_unchanged` | normalization never fails the run |
| `ValidateParametersTest` (3 tests) | the pre-flight check passes valid input, names every bad value, and reports unknown algorithms |
| `AlgorithmSearchTest.test_task_with_llm_keywords` | with the LLM's search keywords, the right algorithm (Voronoi, extract by expression, count points in polygon, buffer) is in the top 3 |
| `…test_common_words_and_numbers_barely_count` | "the", "by" and "500" don't push other algorithms above buffer, without any stopword list |
| `ColumnParametersTest.test_unknown_field_is_rejected_with_the_real_columns` | an unknown `FIELD` is rejected, listing the layer's columns with their values |
| `…test_expression_with_unknown_column_is_rejected` | an expression naming a missing column is rejected (QGIS would run it and match nothing) |
| `…test_valid_columns_pass` | valid field and expression parameters pass |
| `…test_invalid_option_lists_the_options` | an invalid option (`"inside"`) is rejected with QGIS's option list |
| `AlgorithmMetadataTest.test_parameter_flags` | advanced/hidden flags are reported per parameter |
| `ExecuteProcessingTest.test_outputs_get_ids_and_unique_names` | results carry layer ids, and repeated runs get unique layer names |

### `test_workflow.py`: the processing workflow (`agents/workflow.py`, `agents/geoprocessing_flow.py`)

| Test | Checks that |
| --- | --- |
| `RoutingAndWiringTest.test_without_flag_routing_falls_back_to_llm_as_before` | without `is_geoprocessing`, the exact old sequence of LLM calls runs |
| `…test_flag_from_decomposition_skips_routing_call` | with the flag, no routing LLM call is made |
| `…test_failed_routing_falls_back_on_the_decomposition` | if the routing call fails, a task with an algorithm hint/keywords is geoprocessing, and one without is handled by the LLM task |
| `…test_gather_prompt_lists_advanced_params_and_dependency` | advanced parameters are listed separately, and the dependency hint appears |
| `…test_slips_are_normalized_before_execution` | wrong case, near-miss names, and enum labels still run, wired to the right layers |
| `…test_repeated_run_uses_its_own_output` | a second identical run wires to its own buffer, not the first run's |
| `…test_layer_added_by_llm_task_feeds_dependent_task` | a layer added by an "add layer" step feeds the next step |
| `RetryTest.test_preflight_rejection_regathers_without_llm_analysis` | a QGIS-rejected parameter is re-gathered with no error-analysis LLM call |
| `…test_bad_parameter_retries_same_algorithm` | a "bad parameter" failure keeps the algorithm |
| `…test_wrong_algorithm_reselects` | a "wrong algorithm" failure picks another |
| `…test_failed_analysis_falls_back_to_reselection` | if error analysis itself fails, behaviour is as before (re-select) |
| `…test_same_algorithm_retried_only_once` | a second failure with the same algorithm excludes it |
| `FilterStepTest.test_filtered_features_feed_the_next_step_and_the_model` | an extract step feeds only the matching features to the buffer, its `user_note` reaches the summary, and both steps are wired in the exported model |
| `…test_columns_listed_only_for_column_parameters` | the gather prompt lists layer columns (with values) for extract-by-expression, not for buffer |
| `…test_misspelled_column_is_rejected_and_regathered` | a misspelled column is rejected before running; the retry prompt lists the real columns |
| `…test_question_from_the_llm_stops_without_retries` | a `clarification` from the LLM stops the run without retries, and the summary is asked to put the question to the user |
| `…test_empty_result_stops_the_steps_that_use_it` | a filter result with no features stops the steps that depend on it |
| `…test_unknown_field_rejected_before_running` | an unknown `FIELD` is rejected before running, and the retry prompt lists the layer's columns |
| `LlmTaskOutcomeTest.test_tool_error_fails_the_task_and_stops_the_run` | a tool error fails the task instead of being reported as success |
| `…test_error_then_success_is_a_success` | a tool call that failed, then succeeded on a second try, counts as success |
| `…test_selection_feeding_a_processing_step_is_saved_as_a_layer` | a selection made for a later processing step is saved as a layer, so only the selected features are buffered |
| `LayerListingTest.test_every_layer_kind_is_listed` | the layer list the LLM sees describes vector (with geometry), raster, geometry-less and other layer kinds, each with its coordinate system and units |
| `ContextAndNumbersTest.test_decomposition_sees_layers_and_map_view` | splitting the request into tasks sees the loaded layers and the map view |
| `…test_summary_gets_the_numbers` | the summary is given an algorithm's statistics (raster layer statistics' `MEAN`) and the feature count of each result |
| `CheckpointTest.test_steps_survive_the_checkpointer` | executed steps can be read back from the saved conversation state |

### `test_distances.py`: distances in meters (`utils/units.py`, `metric_distances` in `tools/geoprocessing.py`)

| Test | Checks that |
| --- | --- |
| `UnitsTest` (3 tests) | QGIS's own unit names convert to meters (`km`, `feet`; degrees stay degrees); the UTM zone (or polar CRS) of the data is picked; CRS descriptions read `EPSG:4326, degrees` |
| `MetricDistancesTest.test_layer_in_meters_is_left_alone` | nothing changes for a layer in meters |
| `…test_layer_in_degrees_is_reprojected_to_its_utm_zone` | a layer in EPSG:4326 is reprojected to EPSG:32645 (Kathmandu), the step is recorded, and a second distance step reuses it |
| `…test_degrees_given_as_degrees_stay` | a distance the user gave in degrees is used as is |
| `…test_kilometers_become_meters` / `…test_projected_layer_in_feet_gets_feet` | other units are converted, including into a CRS measured in US feet |
| `…test_buffer_of_500_m_is_500_m` | a 500 m buffer of a point in degrees has the area of a 500 m circle |
| `ProcessingRunTest` (3 tests) | a processing buffer of a layer in degrees is 500 m on the ellipsoid; the user and the summary are told; the reprojection is a wired step of the exported model; the prompts show each layer's units |
| `SelectWithinMetersTest` (2 tests) | *select within 1000 m* on a layer in degrees selects the points 0 m and 800 m away, not the one 3 km away; kilometers work too |

### `test_stop.py`: the Stop button (`utils/cancellation.py`)

| Test | Checks that |
| --- | --- |
| `test_algorithm_is_cancelled` / `test_algorithm_runs_without_stop` | a stop cancels an algorithm through its feedback; without one it runs |
| `test_processing_run_stops_before_the_next_step` | after Stop, no further algorithm, LLM call or summary runs |
| `test_general_mode_history_stays_valid_after_a_stop` | the next message after a stop works, the stopped tool call never runs, and every tool call sent to the provider has a result |
| `test_unanswered_tool_calls_get_a_result` | tool calls left without results by a stop get one before the next message |

### `test_data_tools.py`: saving, raster values and data from the web (`tools/io.py`, `tools/analysis.py`, `tools/web_data.py`)

Web replies are scripted, so these run offline, except `LiveServicesTest` (see above).

| Test | Checks that |
| --- | --- |
| `SaveLayerTest` (5 tests) | a temporary result is saved to a GeoPackage and the layer then reads from it; an existing file is only replaced after a Yes; rasters save as GeoTIFF; web layers can't be saved; saving the project names the temporary layers it doesn't keep |
| `RasterToolsTest` (6 tests) | statistics match QGIS's, for the whole raster or the current view; the value at a point or a geocoded place; a missing band or a point outside is an error |
| `BasemapTest` (4 tests) | through *Add a layer*: a saved XYZ connection is added below the other layers with its zoom levels; any tile URL works; an unknown name lists the saved connections; files aren't mistaken for tiles |
| `WebServiceTest` (3 tests) | through *Add a layer* with `service`: a service's layers are listed, and the one asked for is added; an unknown service type lists the supported ones |
| `StacTest` (5 tests) | without an asset, items are listed (map view, newest first, date and cloud filters, image assets only) and nothing is added; with one, the newest item is added; chosen items are mosaicked into one layer; a missing asset lists the others; public `s3://` links stream over HTTPS |
| `AdminBoundariesTest` (2 tests) | geoBoundaries boundaries are added with their license in the layer metadata; a country must be an ISO code |
| `LiveServicesTest` (4 tests, network) | real requests: a WFS's layers, an OGC API Features layer, a Sentinel-2 listing and a Copernicus DEM mosaic, Nepal's 7 provinces |

### `test_graph.py`: General mode's conversation window (`agents/graph.py`)

| Test | Checks that |
| --- | --- |
| `TrimContextTest` (3 tests) | short chats are sent whole; a trimmed window starts at a user message; a request longer than the window is kept whole |
| `GeneralModeHistoryTest.test_every_llm_call_opens_with_a_user_message` | replays a three-request chat that passes the 20-message window mid-request: every LLM call still opens with a user message (Gemini rejected the old window) |
| `StepLimitTest.test_a_request_stops_calling_tools_after_the_limit` | a model that keeps calling tools gets 6 rounds, is then told to answer, and a further tool call becomes a plain reply; the next request starts a new count |

### `test_map_view.py`: the map view given to the model (`utils/map_view.py`)

| Test | Checks that |
| --- | --- |
| `DescribeMapViewTest` (3 tests) | a projected view gives its CRS, scale, QGIS extent string and longitude/latitude bounds; a geographic view keeps degree precision; without a map there's nothing |
| `ModelSeesTheMapViewTest.test_general_mode_sends_it_with_each_call_without_storing_it` | General mode adds the view to the system message of each LLM call, and the saved chat stays unchanged |
| `…test_processing_prompts_include_it` | the parameter-filling prompt and tool-using tasks in Processing mode get the view |

### `test_io.py`: adding layers and zooming (`tools/io.py`, `utils/layer_loading.py`)

| Test | Checks that |
| --- | --- |
| `AddLayerTest.test_every_table_of_a_geopackage` | both tables of a two-layer GeoPackage are added |
| `…test_one_table_of_a_geopackage` | `\|layername=pts` adds just that table, under the given name |
| `…test_format_detected_by_qgis` | FlatGeobuf, ASCII grid and GeoTIFF load as the right layer type, without an extension list |
| `…test_folder_like_the_qgis_browser` | a folder adds its shapefile and GeoTIFF, not the shapefile's side files, text or `.aux.xml` files; subfolders only when asked |
| `…test_empty_folder` | a folder with no layers is an error |
| `…test_not_a_layer` | an HTML file and a missing file are errors, and nothing is added |
| `LoadingThreadTest.test_add_layer_loads_in_the_background` | called from a worker thread, *Add layer* reads the source on that thread (QGIS isn't frozen) and the added layer belongs to the main thread |
| `…test_processing_results_are_added_on_the_main_thread` | a processing result made in a worker thread is added to the project on the main thread |
| `ZoomToPlaceTest.test_zooms_to_the_place_extent_in_the_map_crs` | the map zooms to the place's extent, converted to the map's CRS; other places with the same name are mentioned (the geocoder is replaced, so the test is offline) |
| `…test_a_point_without_extent_keeps_the_scale` | a place with no extent is centred without changing the scale |
| `…test_nothing_found` | an unknown place is an error and the map doesn't move |
| `ProjectSafetyTest.test_remove_layer_cancelled_says_so` | removing a layer needs a Yes, and a No is reported as cancelled (the dialog is replaced) |
| `…test_deleting_a_project_file_asks_first` | a project file is only deleted after a Yes |
| `…test_new_project_asks_before_losing_temporary_layers` | a new project asks first when temporary layers would be lost, naming them |
| `…test_bad_extension_fails_before_closing_anything` | an invalid file name fails before the current project is closed |
| `…test_loading_a_project_asks_when_work_would_be_lost` | loading asks only when unsaved work would be lost |
| `…test_layer_list_shows_coordinate_system` | the layer list gives each layer's CRS and units |

### `test_layer_matching.py`: layer-name matching (`utils/layer_matching.py`)

| Test | Checks that |
| --- | --- |
| `FindBestLayerMatchTest` (5 tests) | extra words in the request ("the rivers layer", "stream network of nepal") still find the layer; the name covering most words wins; near-misses and case; non-English letters are kept; nothing similar gives no match |

### `test_filters.py`: selection tools (`tools/filters.py`)

These call the tools on small memory layers, with a stub map canvas; QGIS's own selection algorithms do the work.

| Test | Checks that |
| --- | --- |
| `SelectByExpressionTest` (7 tests) | `ILIKE` ignores case and the reply lists the selection; an unknown column lists the real columns and leaves the selection alone; selection methods combine; an unknown method lists QGIS's options; an empty result shows the values of the columns used; QGIS functions (`$area = maximum($area)`) work; invalid expressions are errors |
| `SelectByLocationTest` (5 tests) | layers in different CRSs; "within" maps to QGIS's "are within"; only the selected reference features; an unknown predicate lists the options; within a distance in meters |
| `CalculateTest` (4 tests) | counts with a filter; sums over the selection; lengths in the project's units (meters, not degrees); an unknown column lists the real columns |
| `SelectionHelpersTest` (2 tests) | zoom to and clear the selection; column listings show values and ranges |

### `test_model_export.py`: model export (`utils/model_export.py`)

`ModelExportTest` runs one buffer → clip → slope workflow, then checks the exported model:

| Test | Checks that |
| --- | --- |
| `test_steps_collected_in_order` | the three executed steps are collected in task order |
| `test_one_child_per_step` | each step becomes one model algorithm, labelled with its task |
| `test_user_layers_become_model_inputs` | `rivers` and `DEM` become model inputs that default to those layers |
| `test_static_values_kept` | values like the 500 m distance are kept |
| `test_steps_wired_through_child_outputs` | clip's mask comes from buffer's output, and slope's input from clip's |
| `test_only_final_result_is_a_model_output` | intermediate results stay temporary |
| `test_layout_and_validity` | steps are laid out top-down, and QGIS validates every step |
| `test_saved_model_reloads_and_runs` | the `.model3` file reloads and the model runs end to end in QGIS |
| `test_opens_in_model_designer` | QGIS's Model Designer opens it |
| `test_default_models_folder_exists` | the default save folder exists |

`ModelExportEdgeCasesTest` checks that an empty run is an error, that failed and non-processing tasks are skipped, and that a list of input layers becomes one multi-layer input.

### `test_main_thread.py`: running tools on the main thread (`utils/canvas_refresh.py`)

Tools that touch the QGIS project run on the main thread while the LLM works in a background thread.

| Test | Checks that |
| --- | --- |
| `test_tool_result_reaches_worker_with_macos_thread_ids` | a real tool's result reaches the worker even with macOS/Linux-sized thread ids ([issue #62](https://github.com/iamtekson/GeoAgent/issues/62)) |
| `test_function_runs_on_the_main_thread` | the function really runs on the main thread |
| `test_exceptions_reach_the_caller` | a tool's error is raised in the calling thread, with its type and message |
| `test_none_result_is_returned` / `test_arguments_are_passed` | `None` results and arguments come through unchanged |
| `test_call_from_main_thread_runs_directly` | a call made on the main thread runs directly instead of deadlocking |
| `test_without_runner_is_an_error` | calling before the plugin set up its runner is a clear error |

### `test_usage.py`: token usage per request (`llm/usage.py`)

| Test | Checks that |
| --- | --- |
| `TokenUsageTrackerTest` (4 tests) | usage is summed across calls, older providers' `llm_output` counts are read, calls without usage are counted, and the log line reads right in every case |
| `RequestUsageTest.test_processing_request_counts_all_calls` | every LLM call of a processing request is counted, including routing, selection, gathering, error analysis and the summary inside sub-graphs |
| `…test_tool_using_task_counts_all_calls` | tool-calling rounds in a processing task are counted |
| `…test_general_mode_counts_all_calls` | general mode's LLM ⇄ tools loop is counted |
| `…test_provider_without_usage` | a provider that reports no usage gives "not reported by the provider" |

These run the graph the way the plugin's worker thread does (own thread, own event loop), so they also prove that usage tracking reaches nested calls on that path.

### `test_plugin.py`: the plugin itself (`geo_agent.py`, the dialog and `.ui` file)

These use the real `GeoAgent` class, dialog, and background worker thread, with a stub QGIS interface. The numbered tests share one plugin instance and run in order.

| Test | Checks that |
| --- | --- |
| `test_01_chat_bar_has_no_model_buttons` | the chat bar keeps its controls, with no model buttons |
| `test_02_after_run_setting_defaults_to_just_showing` | the Settings tab's *After a processing run* choices, default *Just show the result* |
| `test_03_processing_result_has_model_links` | a processing result ends with *Open in Model Designer · Save as .model3* links; nothing opens by default |
| `test_04_open_link_opens_model_designer` | the open link shows the run in the Model Designer, without errors |
| `test_05_save_link_writes_model3` | the save link writes a `.model3` file (adding the extension) and reports success |
| `test_06_each_link_exports_its_own_run` | links of an earlier run still export that run, not the latest |
| `test_07_setting_opens_designer_after_each_run` | *Open in Model Designer* setting opens the designer automatically |
| `test_08_setting_asks_to_save_after_each_run` | *Ask to save as .model3* setting opens the save dialog automatically |
| `test_09_no_links_without_a_geoprocessing_step` | a run with nothing to export gets no links |
| `test_10_general_mode_unaffected` | general mode answers as before, without links |
| `test_11_token_usage_logged_after_each_request` | each request ends its log with the tokens it used and the session total |
| `test_12_web_links_open_in_browser` | ordinary links in replies open in the web browser |
| `test_13_clear_chat_forgets_runs` | Clear Chat forgets the runs and their links |
| `test_14_after_run_setting_is_saved` | *Save settings* keeps the *After a processing run* choice |
| `test_15_first_message_builds_agent_once` | the first message builds the LLM client and graph once, not twice |
| `test_16_any_changed_setting_rebuilds_agent` | changing max tokens, model name, API key or an Ollama setting (including the context size) applies to the next message; unchanged settings don't rebuild |
| `test_17_initialize_agent_builds_both_modes` | the real provider setup builds both modes (skipped without `langchain-openai`) |
| `test_18_error_log_falls_back_when_file_is_unwritable` | if the error-log file can't be written, the error still reaches the QGIS log |
| `test_19_corrupted_saved_setting_does_not_block_the_panel` | a corrupted saved value is logged and the default kept; the panel still opens |
| `test_20_qgis_messages_keep_their_level_in_the_logs` | QGIS messages shown in the Logs tab keep their level (info stays info) |
| `test_21_send_becomes_stop_and_stops_the_request` | while a request runs, Send reads *Stop*; pressing it stops the request before its algorithm runs, says so in the chat, and Send comes back |
| `test_22_ollama_context_size_is_saved` | *Save settings* keeps the Ollama context size |
| `test_23_ollama_context_size_reaches_the_model_within_its_limit` | the context size is passed to Ollama, but never more than the model supports |
| `test_24_layer_from_an_earlier_request_is_really_reprojected` | a layer GeoAgent loaded in one request, buffered by 500 m in the next, is a real 500 m buffer (about 10.6 km² for a 9.85 km line). Before the fix, its reprojection to UTM kept the degree coordinates, giving a circle around a tiny line |
| `test_99_unload_twice_is_safe` | unloading the plugin twice doesn't fail |
| `UILogHandlerTest.test_deleted_logs_tab_is_dropped_not_crashed_on` | after the Logs tab is deleted (plugin unloaded), logging carries on without errors |

## How it works

- **`_bootstrap.py`**: every test module imports it first. It:
  - starts one offscreen `QgsApplication` with a temporary profile and initializes Processing;
  - makes the plugin importable as `geo_agent`, whatever the folder is called;
  - copies the demo layers to a temp folder: `rivers.shp` (lines) and `DEM.tif` (raster), both EPSG:32644.

  `reset_project()` gives each test a fresh project with just those two layers.
- **`fake_llm.py`**: `FakeLLM` is a real LangChain chat model (`BaseChatModel`). Structured output, tool binding and callbacks such as token tracking go through the same LangChain code as with a real provider; only the answers are scripted.
  - **Scripted answers.** Each structured-output call is answered from a script keyed by schema name (`"TaskDecomposition"`, `"AlgorithmSelection"`, `"ParameterGathering"`, `"ErrorAnalysis"`, `"RouteDecision"`). An answer is a dict of field values, a function of the prompt messages, or an exception to raise.
  - **Plain calls.** Tool-using tasks and the summary get the `tool_calls=` script, then a fixed summary.
  - **Usage.** Every response reports `USAGE` tokens (100 in, 20 out); pass `usage=None` for a provider that reports none.
  - **Call log.** It records every call, so tests can check which LLM calls happened (`llm.names()`, `llm.count(...)`) and what the prompts said (`llm.prompts(...)`).
  - **Helpers.** `task()`, `decomposition()`, `selection()` and `params()` keep scripts short.

## Writing a new test

```python
import unittest

import _bootstrap  # first: starts QGIS and makes `geo_agent` importable
from fake_llm import FakeLLM, decomposition, params, selection, task
from langchain_core.messages import HumanMessage

from geo_agent.agents.workflow import build_workflow_graph


class DissolveTest(unittest.TestCase):
    def setUp(self):
        _bootstrap.reset_project()  # layers: "rivers", "DEM"

    def test_dissolve_rivers(self):
        llm = FakeLLM({
            "TaskDecomposition": [decomposition(task(1, "Dissolve rivers", "dissolve", ["dissolve"], geo=True))],
            "AlgorithmSelection": [selection("native:dissolve")],
            "ParameterGathering": [params(INPUT="rivers")],
        })
        app = build_workflow_graph(llm).compile()
        out = app.invoke({"messages": [HumanMessage(content="dissolve rivers")]}, {"recursion_limit": 100})
        self.assertTrue(out["task_results"][1]["success"], out["task_results"])
```

Guidelines:

- Keep tests offline: script the LLM; never call a real provider. Script web replies too (patch `fetch_json`/`fetch` in `tools/web_data.py`); a test that must reach a real service goes under `@unittest.skipUnless(NETWORK, ...)` as in `test_data_tools.py`.
- Write any files to a `tempfile.mkdtemp()` folder and remove it afterwards.
- Name test files `test_*.py` so discovery finds them.
- Code that opens a modal dialog (`QMessageBox`, `exec()`) blocks headless runs: stub it, as `test_plugin.py` does with `showMessage`.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'qgis'` | Use the Python that ships with QGIS (`python-qgis.bat` on Windows). |
| `ModuleNotFoundError: langgraph` (or another package) | Install the plugin's dependencies into QGIS's Python (Settings tab → *Check / Install Dependencies*). |
| `could not connect to display` (Linux) | Make sure `QT_QPA_PLATFORM=offscreen` is set; `_bootstrap.py` sets it unless the variable already exists. |
| A run hangs | A modal dialog opened somewhere; stub it in the test. |
| `ModuleNotFoundError: No module named 'test_…'` when running a single test | Run single classes or tests from inside `tests/` (see above). |

The tests are not part of the plugin release: `package_plugin.py` excludes the `tests/` folder from the zip.
