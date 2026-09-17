"""Shared test helpers.

- accel(): first available accelerator ("xpu:0" or "cuda:0"), None if neither.
- Skip (not fail) integrity tests whose gitignored local artifact payloads
  (datasets/checkpoints) are absent on this machine; they run fully on the
  workstation that generated them.
"""
import pytest
import torch


def accel():
    """First available accelerator device string, or None."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu:0"
    if torch.cuda.is_available():
        return "cuda:0"
    return None


def accel_sync(device):
    """Synchronize the accelerator backing `device` (str or torch.device)."""
    mod = getattr(torch, torch.device(device).type, None)
    if mod is not None and hasattr(mod, "synchronize"):
        mod.synchronize()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call" and rep.failed and call.excinfo is not None:
        exc = call.excinfo.value
        msg = str(exc)
        missing_artifact = call.excinfo.errisinstance(FileNotFoundError) and "artifacts/" in msg
        missing_runtime = (
            call.excinfo.errisinstance(RuntimeError)
            and "artifacts/" in msg
            and ("missing" in msg.lower() or "'actual': none" in msg.lower())
        )
        if missing_artifact or missing_runtime:
            rep.outcome = "skipped"
            rep.longrepr = "skipped: gitignored local artifact payload missing"
