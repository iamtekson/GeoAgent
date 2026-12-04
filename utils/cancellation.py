# -*- coding: utf-8 -*-
"""
Stopping a request that is running (the chat's Stop button).

The Stop button only sets a flag; the request stops at the next point where
it can do so safely:

- a running processing algorithm is cancelled through its feedback, the way
  QGIS's own Cancel button does it;
- no new LLM call, tool call or graph step starts (CancelCallback, passed to
  every run as a LangChain callback, raises RunCancelled when one would).

An LLM call already waiting for the provider's answer can't be interrupted,
so the request stops once that answer arrives. One request runs at a time
(the chat disables input meanwhile), so the flag is module-wide.
"""
import logging
import threading

from langchain_core.callbacks import BaseCallbackHandler
from qgis.core import QgsProcessingFeedback

_stop_requested = threading.Event()
_lock = threading.Lock()
_feedbacks = []  # feedbacks of the algorithms running right now


class RunCancelled(Exception):
    """The user stopped the request."""

    def __init__(self, message: str = "Stopped by the user."):
        super().__init__(message)


def reset() -> None:
    """Clear a previous stop request; call before starting a request."""
    _stop_requested.clear()
    with _lock:
        _feedbacks.clear()


def request_stop() -> None:
    """Ask the running request to stop (cancels running algorithms now)."""
    _stop_requested.set()
    with _lock:
        running = list(_feedbacks)
    for feedback in running:
        feedback.cancel()


def stop_requested() -> bool:
    return _stop_requested.is_set()


def raise_if_stopped() -> None:
    if _stop_requested.is_set():
        raise RunCancelled()


def processing_feedback() -> QgsProcessingFeedback:
    """Feedback for one algorithm run, cancelled when Stop is pressed.

    Pass it to processing.run(), then call release() with it.
    """
    feedback = QgsProcessingFeedback()
    with _lock:
        _feedbacks.append(feedback)
    if _stop_requested.is_set():
        feedback.cancel()
    return feedback


def release(feedback: QgsProcessingFeedback) -> None:
    with _lock:
        if feedback in _feedbacks:
            _feedbacks.remove(feedback)


class _HideStopWarnings(logging.Filter):
    """LangChain logs a warning for every exception a callback raises, even
    one it re-raises on purpose; a stop isn't something to warn about."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "RunCancelled" not in record.getMessage()


logging.getLogger("langchain_core.callbacks.manager").addFilter(_HideStopWarnings())


class CancelCallback(BaseCallbackHandler):
    """Stops a LangChain/LangGraph run at its next step once Stop is pressed.

    raise_error makes LangChain re-raise RunCancelled from the callback
    instead of logging it, so the run unwinds.
    """

    raise_error = True

    def on_chain_start(self, *args, **kwargs) -> None:  # every graph node
        raise_if_stopped()

    def on_chat_model_start(self, *args, **kwargs) -> None:
        raise_if_stopped()

    def on_llm_start(self, *args, **kwargs) -> None:
        raise_if_stopped()

    def on_tool_start(self, *args, **kwargs) -> None:
        raise_if_stopped()


__all__ = [
    "RunCancelled",
    "CancelCallback",
    "reset",
    "request_stop",
    "stop_requested",
    "raise_if_stopped",
    "processing_feedback",
    "release",
]
