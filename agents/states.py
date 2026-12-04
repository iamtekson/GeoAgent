# -*- coding: utf-8 -*-
"""
State definitions for the GeoAgent LangGraph applications.

Two graphs, two states:
- AgentState: general conversational mode (messages only).
- WorkflowState: the multi-step processing workflow (outer loop of the
  architecture figure: task queue, per-task results, shared outputs).
- GeoTaskState: scoped state for the geoprocessing sub-graph (the
  "GeoProcessing Workflow" box). It never leaks into the parent state,
  which keeps checkpoints small.
"""
from typing import Annotated, Sequence, Optional, Dict, Any, List
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State for the general conversational assistant."""

    messages: Annotated[Sequence[BaseMessage], add_messages]


class WorkflowState(TypedDict, total=False):
    """Parent state for the multi-step processing workflow."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_query: str
    task_queue: List[Dict[str, Any]]
    current_task_index: int
    # task_id -> {success, output_layers, summary, error}
    task_results: Dict[int, Dict[str, Any]]
    # label ("task_1_output") -> layer name/path, for dependency injection
    available_outputs: Dict[str, str]
    # label -> project layer id (unambiguous even if names repeat)
    available_output_ids: Dict[str, str]
    current_task_is_processing: bool
    error_message: Optional[str]
    error_analysis: Optional[Dict[str, Any]]
    # "<layer id>|<EPSG>" -> id of that layer reprojected for metric
    # distances in this request (reused by later tasks)
    reprojected: Dict[str, str]


class GeoTaskState(TypedDict, total=False):
    """Scoped state for the geoprocessing sub-graph (one task at a time)."""

    task: Dict[str, Any]
    user_query: str
    available_outputs: Dict[str, str]
    available_output_ids: Dict[str, str]
    algorithm_candidates: List[Dict[str, Any]]
    excluded_algorithms: List[str]
    selected_algorithm: Optional[str]
    algorithm_metadata: Optional[Dict[str, Any]]
    parameters: Optional[Dict[str, Any]]
    output_layers: List[str]
    output_layer_ids: List[str]
    # algorithm output name ("OUTPUT") -> layer id, for model export
    outputs: Dict[str, str]
    error_message: Optional[str]
    error_diagnosis: Optional[str]
    # True when QGIS rejected the parameters before running (pre-flight check)
    validation_failed: bool
    # algorithm id -> number of failed attempts in this task
    algorithm_failures: Dict[str, int]
    # retry with the same algorithm (re-gather parameters only)
    retry_same_algorithm: bool
    retry_count: int
    success: bool
    # user-facing notes, e.g. a column used in place of the one named
    notes: List[str]
    # question for the user when the LLM can't tell what they meant
    clarification: Optional[str]
    # stop without retrying (clarification needed)
    no_retry: bool
    # unit of the distance values the LLM gave ("meters" unless degrees)
    distance_unit: str
    # reprojections done so distances are in meters (see WorkflowState)
    reprojected: Dict[str, str]
    # those reprojections as steps, for model export
    pre_steps: List[Dict[str, Any]]
    # plain outputs of the algorithm (statistics, counts, ...)
    values: Dict[str, Any]


__all__ = [
    "AgentState",
    "WorkflowState",
    "GeoTaskState",
]
