# -*- coding: utf-8 -*-
"""
Geoprocessing tools for QGIS operations.

Provides algorithm discovery (over the FULL processing registry, all providers),
parameter inspection, and execution with results loaded into the QGIS project.
"""
import html
import math
import os
import re
from typing import Optional, List, Dict, Any, Tuple
from langchain_core.tools import tool
from qgis.core import (
    QgsApplication,
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
)

from ..utils import cancellation
from ..utils.layer_loading import add_to_project, layers_from_source
from ..utils.layer_matching import find_best_layer_match
from ..logger.processing_logger import get_processing_logger

_logger = get_processing_logger()

# ─────────────────────────────────────────────────────────────────────────────
# Algorithm catalog (cached once per session; the registry rarely changes)
# ─────────────────────────────────────────────────────────────────────────────
_ALGORITHM_CATALOG: Optional[List[Dict[str, Any]]] = None

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _plain_help_text(alg: QgsProcessingAlgorithm, max_chars: int = 2000) -> str:
    """Plain-text algorithm help; shortHelpString() may contain HTML.

    This is where providers such as GRASS/SAGA document parameter semantics
    (e.g. that a stream threshold is in cells, not map units), which the bare
    parameter definitions don't carry.
    """
    try:
        text = alg.shortHelpString() or ""
    except Exception:
        return ""
    text = html.unescape(_HTML_TAG_RE.sub(" ", text))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " ..."
    return text


def get_algorithm_catalog(refresh: bool = False) -> List[Dict[str, Any]]:
    """Return all registered algorithms with searchable metadata, cached."""
    global _ALGORITHM_CATALOG
    if _ALGORITHM_CATALOG is not None and not refresh:
        return _ALGORITHM_CATALOG

    catalog: List[Dict[str, Any]] = []
    registry = QgsApplication.processingRegistry()
    for alg in registry.algorithms():
        try:
            tags = [str(t).lower() for t in (alg.tags() or [])]
        except Exception:
            tags = []
        try:
            description = alg.shortDescription() or ""
        except Exception:
            description = ""
        if not description:
            # GRASS/SAGA algorithms typically have no shortDescription; use
            # the first part of their help text so selection can see what
            # they do (only for empty ones to keep the one-off build cheap).
            description = _plain_help_text(alg, max_chars=160)
        catalog.append(
            {
                "id": alg.id(),
                "name": alg.displayName(),
                "provider": alg.provider().id(),
                "tags": tags,
                "description": description,
            }
        )
    _ALGORITHM_CATALOG = catalog
    return catalog


def _words(text: str) -> List[str]:
    """Lowercase words of *text*; pure numbers (values like "500") are left out."""
    return [w for w in re.findall(r"\w+", text.lower()) if not w.isdigit()]


@tool
def find_processing_algorithm(
    query: str,
    keywords: Optional[List[str]] = None,
    provider: Optional[str] = None,
    limit: int = 30,
) -> Dict[str, Any]:
    """
    Find processing algorithms matching a natural-language task description.

    Scores EVERY registered algorithm (all providers) against the words of
    the query and keywords, and returns the top candidates. Each word counts
    by how rare it is in the registry (inverse document frequency): "voronoi"
    counts a lot, while words most algorithms mention ("the", "layer") count
    for almost nothing, so no stopword list is needed. Words found in an
    algorithm's name or id count double. Synonyms come from *keywords*, which
    the LLM generates per task. An empty 'matches' list means nothing
    scored: callers should fall back to selecting from the full catalog.

    Args:
        query: Natural language description, e.g., 'buffer layer by 50m'.
        keywords: Optional extra search terms/synonyms (e.g. LLM-generated:
            ["median", "percentile", "quantile", "zonal", "statistics"]).
        provider: Optional provider id to filter (e.g., "native", "gdal").
        limit: Max number of matches to return.

    Returns:
        Dict with 'matches' (list of {id, name, provider, tags, description}),
        'count', and 'total' (registry size).
    """
    try:
        catalog = get_algorithm_catalog()
        if provider:
            catalog = [e for e in catalog if e["provider"].lower() == provider.lower()]

        texts = [
            (
                f"{e['id']} {e['name']}".lower(),
                " ".join([e["id"], e["name"], *e["tags"], e["description"]]).lower(),
            )
            for e in catalog
        ]
        words = dict.fromkeys(_words(query) + [w for kw in keywords or [] for w in _words(str(kw))])
        weights = {}
        for word in words:
            found_in = sum(1 for _, text in texts if word in text)
            if found_in:
                weights[word] = math.log(len(texts) / found_in)

        scored = []
        for entry, (name, text) in zip(catalog, texts):
            score = sum(w * (2 if word in name else 1) for word, w in weights.items() if word in text)
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda item: item[0], reverse=True)
        matches = [e for _, e in scored[: max(1, limit)]]

        return {
            "matches": matches,
            "count": len(matches),
            "total": len(get_algorithm_catalog()),
            "query": query,
        }
    except Exception as e:
        raise Exception(f"Find algorithm error: {str(e)}")


def _param_optional(param: QgsProcessingParameterDefinition) -> bool:
    try:
        return bool(param.flags() & QgsProcessingParameterDefinition.Flag.FlagOptional)
    except Exception:
        # Fallback: some params may not expose flags cleanly
        return False


def _param_flag(param: QgsProcessingParameterDefinition, flag_name: str) -> bool:
    """True if *param* has the named flag (e.g. 'FlagAdvanced', 'FlagHidden')."""
    try:
        return bool(param.flags() & getattr(QgsProcessingParameterDefinition.Flag, flag_name))
    except Exception:
        return False


def _param_type_name(param: QgsProcessingParameterDefinition) -> str:
    try:
        return param.type()
    except Exception:
        # Some versions may not have .type(); use class name
        return param.__class__.__name__


@tool
def get_algorithm_parameters(algorithm: str) -> Dict[str, Any]:
    """
    Inspect an algorithm and return its parameter and output definitions.

    Args:
        algorithm: Algorithm id, e.g., 'native:buffer'.

    Returns:
        Dict containing algorithm metadata, plain-text help describing what
        the algorithm does and its parameter semantics, parameters, and outputs.
    """
    try:
        registry = QgsApplication.processingRegistry()
        alg = registry.algorithmById(algorithm)
        if alg is None:
            raise Exception(f"Algorithm not found: {algorithm}")

        # Parameters
        params: List[Dict[str, Any]] = []
        for p in alg.parameterDefinitions():
            item: Dict[str, Any] = {
                "name": p.name(),
                "description": p.description(),
                "type": _param_type_name(p),
                "optional": _param_optional(p),
                # Advanced/hidden params are collapsed or invisible in the
                # QGIS algorithm dialog; the gather step keeps them at default.
                "advanced": _param_flag(p, "FlagAdvanced"),
                "hidden": _param_flag(p, "FlagHidden"),
                "default": p.defaultValue(),
            }
            if isinstance(p, QgsProcessingParameterEnum):
                item["options"] = list(p.options())
                item["allowMultiple"] = bool(p.allowMultiple())
            params.append(item)

        # Outputs
        outputs: List[Dict[str, Any]] = [
            {
                "name": o.name(),
                "description": o.description(),
                "type": _param_type_name(o),
            }
            for o in alg.destinationParameterDefinitions()
        ]

        return {
            "id": alg.id(),
            "name": alg.displayName(),
            "provider": alg.provider().id(),
            "help": _plain_help_text(alg),
            "parameters": params,
            "outputs": outputs,
        }
    except Exception as e:
        raise Exception(f"Describe algorithm error: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# Parameter normalization & pre-flight validation
#
# Rule: a value is only rewritten when QGIS itself would reject it, so values
# that work today pass through untouched. The one exception is a reference to
# an output of the current workflow (label or layer name), which is pinned to
# that output's layer id so a same-named older layer can't be picked instead.
# ─────────────────────────────────────────────────────────────────────────────

# Parameter types whose value is a single layer reference (or a list of them
# for "multilayer"); vector/raster restricts which layers fuzzy matching sees.
_VECTOR_PARAM_TYPES = {"source", "vector"}
_RASTER_PARAM_TYPES = {"raster"}
LAYER_PARAM_TYPES = _VECTOR_PARAM_TYPES | _RASTER_PARAM_TYPES | {
    "layer",
    "mesh",
    "pointcloud",
    "multilayer",
}


def _processing_context() -> QgsProcessingContext:
    """A context set up the same way processing.run() sets up its own."""
    try:
        from processing.tools.dataobjects import createContext

        return createContext()
    except Exception:
        from qgis.core import QgsProject

        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        return context


def _acceptable(definition, value, context) -> bool:
    try:
        return bool(definition.checkValueIsAcceptable(value, context))
    except Exception:
        return True  # can't tell; leave the value alone


def _candidate_layers(param_type: str) -> Dict[str, Any]:
    """Project layers (id -> layer) compatible with a layer parameter type."""
    from qgis.core import QgsProject, QgsVectorLayer, QgsRasterLayer

    layers = QgsProject.instance().mapLayers()
    if param_type in _VECTOR_PARAM_TYPES:
        return {i: l for i, l in layers.items() if isinstance(l, QgsVectorLayer)}
    if param_type in _RASTER_PARAM_TYPES:
        return {i: l for i, l in layers.items() if isinstance(l, QgsRasterLayer)}
    return dict(layers)


def _resolve_layer_reference(
    value: Any, definition, context, output_refs: Dict[str, str]
) -> Tuple[Any, Optional[str]]:
    """Resolve one layer reference; returns (value, note-if-changed)."""
    from qgis.core import QgsProject

    if not isinstance(value, str) or not value.strip():
        return value, None
    project = QgsProject.instance()
    text = value.strip()

    # 1. Output label of an earlier task ("task_2_output" / "@task_2_output")
    label = text.lstrip("@").strip()
    for key, layer_id in output_refs.items():
        if label.lower() == key.lower() and project.mapLayer(layer_id):
            return layer_id, f"{value!r} -> output {key}"

    # 2. Display name of an output of this workflow: pin it to that layer
    for key, layer_id in output_refs.items():
        layer = project.mapLayer(layer_id)
        if layer and layer.name() == text and text != layer_id:
            return layer_id, f"{value!r} -> output {key} (layer id)"

    # 3. Already acceptable (exact layer name, id, or file path): keep
    if _acceptable(definition, value, context):
        return value, None

    # 4. Fuzzy match against compatible project layers
    candidates = _candidate_layers(definition.type())
    if not candidates:
        return value, None
    names = [layer.name() for layer in candidates.values()]
    match = find_best_layer_match(text, names)
    if match:
        for layer_id, layer in candidates.items():
            if layer.name() == match and _acceptable(definition, layer_id, context):
                return layer_id, f"{value!r} -> layer '{match}'"
    return value, None


def _resolve_enum(value: Any, definition, context) -> Tuple[Any, Optional[str]]:
    """Map an enum label (e.g. 'Round') to what QGIS expects (index or label)."""
    if _acceptable(definition, value, context):
        return value, None
    try:
        options = [str(o) for o in definition.options()]
        static = bool(getattr(definition, "usesStaticStrings", lambda: False)())
        multiple = bool(definition.allowMultiple())
    except Exception:
        return value, None

    def one(v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip().lower()
            if not static and re.fullmatch(r"-?\d+", s):
                return int(s)
            exact = [i for i, o in enumerate(options) if o.lower() == s]
            partial = [i for i, o in enumerate(options) if s and (s in o.lower() or o.lower() in s)]
            hits = exact or partial
            if len(hits) == 1:
                return options[hits[0]] if static else hits[0]
        elif isinstance(v, int) and not isinstance(v, bool) and static:
            if 0 <= v < len(options):
                return options[v]
        return v

    fixed = [one(v) for v in value] if (multiple and isinstance(value, list)) else one(value)
    if fixed != value and _acceptable(definition, fixed, context):
        return fixed, f"{value!r} -> {fixed!r}"
    return value, None


def normalize_parameters(
    algorithm: str,
    parameters: Dict[str, Any],
    output_refs: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Repair common LLM slips in a parameter dict before execution.

    - parameter names in the wrong case ("input" -> "INPUT")
    - references to earlier outputs ("task_1_output" -> that layer's id)
    - near-miss layer names ("River" -> layer "rivers")
    - enum labels instead of indexes ("Round" -> 0)

    Args:
        algorithm: Algorithm id.
        parameters: Parameter dict as gathered.
        output_refs: Workflow output label -> layer id.

    Returns:
        (parameters, notes): the repaired dict (a copy) and one note per change.
        On any internal error the input is returned unchanged.
    """
    params = dict(parameters)
    notes: List[str] = []
    try:
        alg = QgsApplication.processingRegistry().algorithmById(algorithm)
        if alg is None:
            return params, notes
        context = _processing_context()
        refs = output_refs or {}

        definitions = {d.name(): d for d in alg.parameterDefinitions()}
        lower_names = {name.lower(): name for name in definitions}
        for key in list(params):
            if key not in definitions and key.lower() in lower_names:
                canonical = lower_names[key.lower()]
                if canonical not in params:
                    params[canonical] = params.pop(key)
                    notes.append(f"{key} -> {canonical}")

        for name, definition in definitions.items():
            if name not in params or definition.isDestination():
                continue
            value = params[name]
            param_type = definition.type()
            note = None
            if param_type in LAYER_PARAM_TYPES:
                if isinstance(value, list):
                    fixed = []
                    for v in value:
                        fv, n = _resolve_layer_reference(v, definition, context, refs)
                        fixed.append(fv)
                        note = note or n
                    # Only keep the list rewrite if QGIS accepts the result
                    if note and (
                        _acceptable(definition, fixed, context)
                        or not _acceptable(definition, value, context)
                    ):
                        value = fixed
                    else:
                        note = None
                else:
                    value, note = _resolve_layer_reference(value, definition, context, refs)
            elif param_type == "enum":
                value, note = _resolve_enum(value, definition, context)
            if note:
                params[name] = value
                notes.append(f"{name}: {note}")
    except Exception as e:
        _logger.warning(f"Parameter normalization skipped: {e}")
        return dict(parameters), []
    return params, notes


# ─────────────────────────────────────────────────────────────────────────────
# Column names in field / expression parameters
#
# QGIS's own check doesn't look at column names: a wrong FIELD fails only
# when the algorithm runs, and an expression naming a missing column runs
# "successfully" and matches nothing. The pre-flight check verifies them
# against the layer each parameter belongs to (its parent parameter) and
# lists the real columns, so the LLM can pick the right one.
# ─────────────────────────────────────────────────────────────────────────────
def _parent_vector_layer(definition, parameters: Dict[str, Any], context):
    """The vector layer a field/expression parameter refers to, if known."""
    from qgis.core import QgsProcessingUtils, QgsVectorLayer

    parent = getattr(definition, "parentLayerParameterName", lambda: "")()
    value = parameters.get(parent) if parent else None
    if isinstance(value, QgsVectorLayer):
        return value
    if not isinstance(value, str) or not value:
        return None
    layer = QgsProcessingUtils.mapLayerFromString(value, context)
    return layer if isinstance(layer, QgsVectorLayer) else None


def _column_problems(alg, parameters: Dict[str, Any], context) -> List[str]:
    """Columns named in field/expression parameters that their layer lacks."""
    from qgis.core import QgsExpression, QgsExpressionContext, QgsExpressionContextUtils
    from ..utils.layer_columns import describe_columns

    problems = []
    for definition in alg.parameterDefinitions():
        name = definition.name()
        value = parameters.get(name)
        if definition.type() not in ("field", "expression") or value in (None, "", []):
            continue
        layer = _parent_vector_layer(definition, parameters, context)
        if layer is None:
            continue
        columns = f"Columns of '{layer.name()}': {describe_columns(layer)}"
        if definition.type() == "field":
            names = value if isinstance(value, (list, tuple)) else str(value).split(";")
            missing = [n for n in names if layer.fields().lookupField(str(n)) < 0]
            if missing:
                problems.append(f"{name}: no column {', '.join(map(repr, missing))}. {columns}")
            continue
        expression = QgsExpression(str(value))
        if expression.hasParserError():
            problems.append(f"{name}: invalid expression: {expression.parserErrorString()}")
            continue
        expression.prepare(
            QgsExpressionContext(QgsExpressionContextUtils.globalProjectLayerScopes(layer))
        )
        if expression.hasEvalError():
            problems.append(f"{name}: {expression.evalErrorString()}. {columns}")
    return problems


def validate_parameters(algorithm: str, parameters: Dict[str, Any]) -> List[str]:
    """Run QGIS's own parameter check (the same one processing.run() does),
    plus a check of the column names in field/expression parameters.

    Returns a list of problems (empty when valid). Apart from column names
    (which would fail or silently match nothing when run), the pass/fail
    decision is exactly QGIS's checkParameterValues(), so nothing that would
    run is rejected; the per-parameter lines just name every bad value at
    once, with the valid options of option lists. If the check itself errors,
    returns [] and leaves it to execution.
    """
    try:
        alg = QgsApplication.processingRegistry().algorithmById(algorithm)
        if alg is None:
            return [f"Algorithm not found: {algorithm}"]
        context = _processing_context()
        ok, message = alg.checkParameterValues(parameters, context)
        if ok:
            return _column_problems(alg, parameters, context)
        problems = [message] if message else []
        for definition in alg.parameterDefinitions():
            if definition.isDestination():
                continue
            value = parameters.get(definition.name())
            if _acceptable(definition, value, context):
                continue
            line = f"{definition.name()} ({definition.description()}): {value!r} is not a valid value"
            if isinstance(definition, QgsProcessingParameterEnum):
                problems.append(f"{line}; options: {list(definition.options())}")
            elif not any(definition.name() in p for p in problems):
                problems.append(line)
        return problems or ["QGIS rejected the parameter values"]
    except Exception as e:
        _logger.warning(f"Parameter validation skipped: {e}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Distances
#
# A distance parameter is in the units of its layer's coordinate system. The
# model gives distances in meters; before running, they are converted into
# the layer's units, and a vector layer in degrees (where "500 m" is no fixed
# number of degrees) is first reprojected to the UTM zone of its data. The
# reprojection is a real step: it is recorded for model export and its
# result is added to the project, so nothing happens out of sight.
# ─────────────────────────────────────────────────────────────────────────────
def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _layer_from_value(value: Any, context):
    """The layer a parameter value refers to (id, name, path or source definition)."""
    from qgis.core import QgsMapLayer, QgsProcessingFeatureSourceDefinition, QgsProcessingUtils

    if isinstance(value, QgsMapLayer):
        return value
    if isinstance(value, QgsProcessingFeatureSourceDefinition):
        value = value.source.staticValue()
    if isinstance(value, str) and value:
        return QgsProcessingUtils.mapLayerFromString(value, context)
    return None


def _reproject_for_meters(layer, value: Any, reprojected: Dict[str, str]):
    """(layer id, step or None, target CRS, span) of *layer* in its UTM zone.

    Reuses an earlier reprojection of the same layer from this request.
    """
    from qgis.core import QgsProcessingFeatureSourceDefinition, QgsProject
    from ..utils.units import crs_works, local_metric_crs

    # A reprojection from a CRS QGIS can't transform would copy the
    # coordinates unchanged: stop rather than run on that
    if not crs_works(layer.crs()):
        raise RuntimeError(
            f"QGIS can't transform the coordinates of '{layer.name()}' ({layer.crs().authid()}). "
            "Remove the layer and add it again, or restart QGIS."
        )

    extent = layer.extent()
    if isinstance(value, QgsProcessingFeatureSourceDefinition) and value.selectedFeaturesOnly:
        extent = layer.boundingBoxOfSelected()
    target, span = local_metric_crs(extent, layer.crs())
    if target is None:
        return None, None, None, 0.0
    key = f"{layer.id()}|{target.authid()}"
    if reprojected.get(key) and QgsProject.instance().mapLayer(reprojected[key]):
        return reprojected[key], None, target, span

    output = run_algorithm(
        "native:reprojectlayer",
        {"INPUT": value, "TARGET_CRS": target, "OUTPUT": "TEMPORARY_OUTPUT"},
    )["OUTPUT"]
    output.setName(_unique_layer_name(f"{layer.name()} ({target.authid()})"))
    add_to_project([output])
    reprojected[key] = output.id()
    step = {
        "algorithm": "native:reprojectlayer",
        "operation": f"Reproject {layer.name()} to {target.authid()} to measure distances in meters",
        "parameters": {
            "INPUT": value if isinstance(value, str) else layer.id(),
            "TARGET_CRS": target.authid(),
            "OUTPUT": "TEMPORARY_OUTPUT",
        },
        "outputs": {"OUTPUT": output.id()},
    }
    return output.id(), step, target, span


def metric_distances(
    algorithm: str,
    parameters: Dict[str, Any],
    distance_unit: str = "meters",
    reprojected: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[str], List[Dict[str, Any]]]:
    """Make the distance parameters mean what the user said.

    Distances come in *distance_unit* (normally meters). Each one is
    converted into its layer's units; a vector layer in degrees is replaced
    by a copy reprojected to its UTM zone first. Degrees given as degrees are
    left alone.

    Args:
        algorithm: Algorithm id.
        parameters: Checked parameters.
        distance_unit: Unit of the distance values ('meters', 'kilometers',
            'feet', 'degrees', ...; QGIS's unit names).
        reprojected: Reprojections made earlier in this request (updated).

    Returns:
        (parameters, notes for the user, reprojection steps that ran).
    """
    from qgis.core import QgsVectorLayer
    from ..utils.units import meters_per_unit, meters_to_crs_units

    params = dict(parameters)
    reprojected = reprojected if reprojected is not None else {}
    factor = meters_per_unit(distance_unit)
    alg = QgsApplication.processingRegistry().algorithmById(algorithm)
    if factor is None or alg is None:
        return params, [], []

    context = _processing_context()
    notes: List[str] = []
    steps: List[Dict[str, Any]] = []
    # parent parameter -> [(distance parameter, meters)] for layers in degrees
    in_degrees: Dict[str, List[Tuple[str, float]]] = {}
    for definition in alg.parameterDefinitions():
        name = definition.name()
        value = _number(params.get(name))
        if definition.type() != "distance" or not value:
            continue
        meters = value * factor
        parent = definition.parentParameterName()
        layer = _layer_from_value(params.get(parent), context) if parent else None
        if layer is None or not layer.crs().isValid():
            params[name] = meters
            continue
        crs = layer.crs()
        if crs.isGeographic():
            if isinstance(layer, QgsVectorLayer):
                in_degrees.setdefault(parent, []).append((name, meters))
            else:
                notes.append(
                    f"'{layer.name()}' is in degrees ({crs.authid()}), so {name} = {value:g} was "
                    "used in degrees. Reproject it to a projected coordinate system to use meters."
                )
            continue
        converted = meters_to_crs_units(meters, crs)
        if converted is None:
            continue
        params[name] = converted
        if abs(converted - meters) > 1e-9 * max(1.0, abs(meters)):
            notes.append(
                f"{name}: {meters:g} m is {converted:g} in the units of '{layer.name()}' ({crs.authid()})."
            )

    for parent, distances in in_degrees.items():
        value = params.get(parent)
        layer = _layer_from_value(value, context)
        layer_id, step, target, span = _reproject_for_meters(layer, value, reprojected)
        shown = ", ".join(f"{n} = {m:g} m" for n, m in distances)
        if layer_id is None:
            notes.append(
                f"'{layer.name()}' is in degrees and has no features to place it, "
                f"so {shown} could not be converted."
            )
            continue
        params[parent] = layer_id
        for name, meters in distances:
            params[name] = meters
        if step:
            steps.append(step)
        note = (
            f"'{layer.name()}' is in degrees ({layer.crs().authid()}), so it was reprojected to "
            f"{target.authid()} ({target.description()}) to measure {shown}; the result is in {target.authid()}."
        )
        if span > 18:
            note += " The data spans a large area, so distances far from its center are approximate."
        notes.append(note)
    return params, notes, steps


def _unique_layer_name(base: str) -> str:
    """Return a project-unique layer name derived from *base*."""
    from qgis.core import QgsProject

    project = QgsProject.instance()
    if not project.mapLayersByName(base):
        return base
    i = 2
    while project.mapLayersByName(f"{base} ({i})"):
        i += 1
    return f"{base} ({i})"


def _result_values(result: Dict[str, Any]) -> Dict[str, Any]:
    """Plain values among an algorithm's outputs (statistics, counts, ...).

    Algorithms such as raster layer statistics return their numbers this
    way; layers and file paths are left out.
    """
    values = {}
    for name, value in result.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            values[name] = value
        elif isinstance(value, str) and value and len(value) <= 200 and value != "TEMPORARY_OUTPUT":
            path = value.split("|")[0]
            if not os.path.splitext(path)[1] and not os.path.exists(path):
                values[name] = value
    return values


def run_algorithm(algorithm: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
    """processing.run() that stops when the user presses Stop.

    Raises RunCancelled when stopped; a cancelled algorithm returns an empty
    or partial result instead of an error, which must not be used.
    """
    import processing

    feedback = cancellation.processing_feedback()
    try:
        result = processing.run(algorithm, parameters, feedback=feedback)
    finally:
        cancellation.release(feedback)
    if feedback.isCanceled():
        raise cancellation.RunCancelled()
    return result


@tool
def execute_processing(algorithm: str, parameters: dict, **kwargs) -> dict:
    """
    Execute a processing algorithm and load results into the QGIS map.

    Returns a dict with 'success', 'output_layers' (project layer names usable
    as inputs for follow-up tasks), 'output_layer_ids' (same order), 'outputs'
    (algorithm output name -> layer id), 'values' (plain outputs such as
    statistics), and the raw result.
    """
    try:
        from qgis.core import QgsProject, QgsMapLayer

        if "OUTPUT" not in parameters:
            parameters["OUTPUT"] = "TEMPORARY_OUTPUT"

        result = run_algorithm(algorithm, parameters)

        project = QgsProject.instance()
        output_layers: List[str] = []
        output_layer_ids: List[str] = []
        outputs: Dict[str, str] = {}
        base_name = f"Result - {algorithm.split(':')[-1]}"

        # Load every output layer/path into the project and record a usable
        # reference (project layer name + id) for downstream tasks. This runs
        # in the worker thread; add_to_project adds them on the main thread.
        for output_name, value in result.items():
            if isinstance(value, QgsMapLayer):
                if project.mapLayer(value.id()) is None:
                    # Temporary outputs come back with generic names
                    # ("Buffered"); keep them unique so they can't be confused
                    # with an earlier result of the same algorithm.
                    value.setName(_unique_layer_name(value.name() or base_name))
                    add_to_project([value])
                output_layers.append(value.name())
                output_layer_ids.append(value.id())
                outputs[output_name] = value.id()
            elif isinstance(value, str) and value and value != "TEMPORARY_OUTPUT":
                path = value.split("|")[0]
                if not os.path.splitext(path)[1] and not os.path.exists(path):
                    continue  # not a loadable path (plain string result)
                # QGIS detects the format; reports and other files give no layer
                for lyr in layers_from_source(value):
                    lyr.setName(_unique_layer_name(base_name))
                    add_to_project([lyr])
                    output_layers.append(lyr.name())
                    output_layer_ids.append(lyr.id())
                    outputs.setdefault(output_name, lyr.id())

        return {
            "algorithm": algorithm,
            "parameters": {k: str(v) for k, v in parameters.items()},
            "success": True,
            "layer_added": bool(output_layers),
            "output_layers": output_layers,
            "output_layer_ids": output_layer_ids,
            "outputs": outputs,
            "values": _result_values(result),
            "result": {k: str(v) for k, v in result.items()},
        }
    except cancellation.RunCancelled:
        raise  # the user pressed Stop: not a failure to analyse or retry
    except Exception as e:
        import traceback

        return {
            "algorithm": algorithm,
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


__all__ = [
    "execute_processing",
    "get_algorithm_parameters",
    "find_processing_algorithm",
    "get_algorithm_catalog",
    "normalize_parameters",
    "validate_parameters",
    "metric_distances",
    "run_algorithm",
]
