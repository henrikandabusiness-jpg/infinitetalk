"""Staged deadlines shared by the boot script and the worker.

The ComfyUI wait must stay strictly under the deadline that kills a job
subprocess, so a stuck server is abandoned before a stuck render is.
"""

COMFY_WAIT_SECONDS = 5400
JOB_KILL_SECONDS = 7200
MEMORY_REFUSE_SECONDS = 10

HEARTBEAT_SECONDS = 45
POLL_EMPTY_SECONDS = 10
IDLE_EXIT_SECONDS = 600

UPLOAD_ATTEMPTS = 4
UPLOAD_BUDGET_SECONDS = 960
# Sleeps between the four attempts. Their sum stays inside the 960s budget
# even before the transfer time is counted.
UPLOAD_BACKOFF_SECONDS = (30, 90, 240)

PROGRESS_LOG_SECONDS = 30
LOG_TAIL_LINES = 50

if not COMFY_WAIT_SECONDS < JOB_KILL_SECONDS:
    raise RuntimeError("ComfyUI wait must be shorter than the job kill deadline")
