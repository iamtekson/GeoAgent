from concurrent.futures import ThreadPoolExecutor

from qgis.PyQt.QtCore import QThread, pyqtSignal

from .usage import TokenUsageTracker
from ..utils.cancellation import CancelCallback, RunCancelled, stop_requested


class _SessionExecutor(ThreadPoolExecutor):
    """Worker threads that live as long as QGIS.

    The graph runs its steps (tools, processing, layer loading) in the event
    loop's default executor. Layers and coordinate systems made in a thread
    are tied to that thread's PROJ context: when the thread ends, QGIS can no
    longer transform them, and silently leaves coordinates as they are (a
    reprojection that copies coordinates unchanged, a 500 m buffer drawn as
    500 degrees). So the threads are kept for the whole session instead of a
    new pool per request: asyncio's shutdown when a request's loop closes is
    ignored. Python still joins the idle threads when QGIS exits.
    """

    def shutdown(self, wait=True, *, cancel_futures=False):
        return None


_EXECUTOR = _SessionExecutor(max_workers=4, thread_name_prefix="geoagent")


class LLMWorker(QThread):
    """Worker thread for non-blocking LLM inference."""

    finished = pyqtSignal()  # Emitted when inference complete
    error = pyqtSignal(str)  # Emitted on error
    result_ready = pyqtSignal(object)  # Emitted result (AIMessage, ToolMessage, etc.)
    cancelled = pyqtSignal()  # Emitted when the user stopped the request

    def __init__(self, app, thread_id: str, messages, invoke_app_async):
        super().__init__()
        self.app = app
        self.thread_id = thread_id
        self.messages = messages
        self.invoke_app_async = invoke_app_async
        # Token usage of every LLM call this request makes (read once finished)
        self.usage = TokenUsageTracker()

    def run(self):
        """Run LLM inference in background thread."""
        try:
            import asyncio

            # Create event loop for this thread; its steps run in the
            # session-wide threads (see _SessionExecutor)
            loop = asyncio.new_event_loop()
            loop.set_default_executor(_EXECUTOR)
            asyncio.set_event_loop(loop)
            try:
                # Run async invoke - returns the last message (could be AIMessage, ToolMessage, etc.)
                last_msg = loop.run_until_complete(
                    self.invoke_app_async(
                        self.app,
                        thread_id=self.thread_id,
                        messages=self.messages,
                        # CancelCallback stops the run at its next step after Stop
                        callbacks=[self.usage, CancelCallback()],
                    )
                )
                self.result_ready.emit(last_msg)
            finally:
                loop.close()
        except RunCancelled:
            self.cancelled.emit()
        except Exception as e:
            # An error after Stop comes from the stop itself (whatever wrapped it)
            if stop_requested():
                self.cancelled.emit()
            else:
                self.error.emit(str(e))
        finally:
            self.finished.emit()
