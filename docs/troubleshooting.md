# Troubleshooting

| Problem | What to do |
| --- | --- |
| "Some required packages aren't installed yet" | Settings tab ▸ **Check / Install Dependencies**, then restart QGIS if the message persists. See [Installation](installation.md#install-the-python-dependencies). |
| Ollama connection failed | Check that `ollama serve` is running and that the base URL is `http://localhost:11434` (or wherever your server runs). |
| "Model not installed" (Ollama) | Accept GeoAgent's offer to download it, or run `ollama pull <model>` yourself. |
| The model doesn't respond | Check the API key and model name in the Settings tab, and your internet connection. |
| "Layer not found" | Ask "Which layers are loaded?" in General mode and use that name, or give the file path. |
| Wrong algorithm or parameters | Rephrase with the operation and units stated explicitly. The [Logs tab](user-guide/logs-and-usage.md) shows what was chosen and why. |
| A task failed after retries | The reply and the Logs tab explain why. Often a layer has the wrong geometry type or CRS for the operation, or a field name doesn't exist. |
| Processing results are poor with a small local model | Check that **Context Size** (Settings tab, Ollama) is at least 16,384, then try a larger model (8B parameters or more) or a cloud provider. See [LLM providers](llm-providers.md). |
| Ollama runs out of memory | Lower **Context Size** in the Settings tab, or use a smaller model. |
| A request takes too long | Press **Stop** (the Send button while a request runs). |
| "I stopped after 6 rounds of tool use" | General mode's [step limit](user-guide/general-mode.md#step-limit). Ask it to continue, or split the request into smaller ones. |
| A layer reprojected to a UTM zone appeared | The layer was in degrees and a step used a distance; see [Distances and coordinate systems](user-guide/processing-mode.md#distances-and-coordinate-systems). |
| Web data (basemap, imagery, boundaries, services) doesn't load | Check your internet connection and QGIS's network settings (**Settings ▸ Options ▸ Network**), which GeoAgent uses, including a proxy. |
| A result is gone after reopening the project | Processing results and downloads are temporary. Save them as files first; see [Temporary layers](user-guide/general-mode.md#temporary-layers). |
| No model links under a result | Only runs with at least one successful geoprocessing step can be exported. See [Model export](user-guide/model-export.md). |
| `Error executing tool ...: Thread <id> result not found in runner` (macOS, Linux) | A bug in GeoAgent 0.6.0 and earlier: the tool ran, but its result was lost on the way back. Update GeoAgent from **Plugins ▸ Manage and Install Plugins**. |
| The plugin misbehaves after an update | Restart QGIS, or disable and re-enable the plugin. |

When reporting a bug, [open an issue](https://github.com/iamtekson/GeoAgent/issues). Include your QGIS version, the GeoAgent version, your provider and model, and the relevant lines from the Logs tab.
