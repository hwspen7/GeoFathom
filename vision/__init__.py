"""Georeferenced mask prediction and raster-to-vector tracing."""

# Native ORT may initialize its telemetry provider at import time, before
# session-level disable_telemetry_events() can take effect. Keep local model
# execution offline with respect to runtime usage reporting from startup.
import os as _os
_os.environ["ORT_DISABLE_TELEMETRY"] = "1"
