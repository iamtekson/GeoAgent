# -*- coding: utf-8 -*-
"""
Web requests through QGIS's own network stack.

QgsBlockingNetworkRequest uses the proxy, SSL and authentication settings
from QGIS's Options, like the rest of QGIS, and is made for background
threads. Requests are cancelled when the user presses Stop.
"""
import json
from typing import Any, Optional

from qgis.PyQt.QtCore import QByteArray, QUrl
from qgis.PyQt.QtNetwork import QNetworkRequest
from qgis.core import QgsBlockingNetworkRequest

from . import cancellation


class RequestError(Exception):
    """A web request failed (message says why)."""


def fetch(url: str, json_body: Optional[Any] = None) -> bytes:
    """GET *url* (or POST *json_body* as JSON); returns the response body.

    Raises RequestError on failure, RunCancelled when stopped.
    """
    request = QNetworkRequest(QUrl(url))
    blocking = QgsBlockingNetworkRequest()
    feedback = cancellation.processing_feedback()
    try:
        if json_body is None:
            error = blocking.get(request, False, feedback)
        else:
            request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
            data = QByteArray(json.dumps(json_body).encode("utf-8"))
            error = blocking.post(request, data, False, feedback)
    finally:
        cancellation.release(feedback)
    if feedback.isCanceled():
        raise cancellation.RunCancelled()
    if error != QgsBlockingNetworkRequest.ErrorCode.NoError:
        body = bytes(blocking.reply().content() or b"")[:300].decode("utf-8", "replace")
        raise RequestError(f"{blocking.errorMessage()} {body}".strip())
    return bytes(blocking.reply().content())


def fetch_json(url: str, json_body: Optional[Any] = None) -> Any:
    """fetch() and parse the reply as JSON."""
    content = fetch(url, json_body)
    try:
        return json.loads(content.decode("utf-8"))
    except ValueError as e:
        raise RequestError(f"The reply from {url} is not JSON: {e}") from e


__all__ = ["RequestError", "fetch", "fetch_json"]
