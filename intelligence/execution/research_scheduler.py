"""Service-owned research orchestration, independent of browser lifetime."""

import logging
import os
from threading import Event, Thread
from storage.database import database_path, job_database_override


def start_scheduler():
    stop = Event()
    # External-worker installations schedule from the worker loop instead.
    if os.getenv("GEOFATHOM_EXTERNAL_WORKER") == "1":
        return stop, None
    path = str(database_path().resolve())

    def run():
        token = job_database_override.set(path)
        try:
            from .research_executor import advance_autonomous

            while not stop.wait(0.5):
                try:
                    advance_autonomous()
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Research orchestration tick failed"
                    )
        finally:
            job_database_override.reset(token)

    thread = Thread(
        target=run, name="geofathom-research-scheduler", daemon=True
    )
    thread.start()
    return stop, thread
