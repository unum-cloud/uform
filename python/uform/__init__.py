"""Distributed training and inference engine for multi-modal perception.

File: python/uform/__init__.py
Author: Ash Vardanian
Date: February 21, 2023
"""

import asyncio
from typing import TYPE_CHECKING

from uform.lib import *  # noqa: F403
from uform.lib import (
    GPUDevice,
    Status,
    __version__ as __version__,
    _capabilities_available,
    _capabilities_compiled,
    _encoder_dtypes_compiled,
    _gpu_devices,
    _training_compiled,
    _version,
)

version: str
"""The library's semantic version."""

capabilities_compiled: str
"""The hardware capabilities this binary was compiled with."""

capabilities_available: str
"""The hardware capabilities this machine offers."""

training_compiled: bool
"""Whether the linked library was built with training."""

encoder_dtypes_compiled: int
"""The block-product dtypes this build's encoder compiles, bit `n` standing for the `Scalar` valued `n`."""

gpu_devices: tuple[GPUDevice, ...]
"""Every GPU this process can drive, listed anew on each read, so importing the package opens none."""

_READS = {
    "version": _version,
    "capabilities_compiled": _capabilities_compiled,
    "capabilities_available": _capabilities_available,
    "training_compiled": _training_compiled,
    "encoder_dtypes_compiled": _encoder_dtypes_compiled,
    "gpu_devices": _gpu_devices,
}

if not TYPE_CHECKING:  # a checker seeing this would accept every misspelled name

    def __getattr__(name):
        if name in _READS:
            return _READS[name]()
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


async def _settled(call):
    """Answers what `call.wait()` answers, without parking a thread on the call.

    Polls `call.status`, and while it is deferred, re-polls on the next turn of the running loop
    through a future `loop.call_soon` resolves, then calls `wait()`, which no longer blocks.
    """

    def resolve(turn):
        # A cancelled task leaves its turn done; setting it again logs and keeps the task alive.
        if not turn.done():
            turn.set_result(None)

    loop = asyncio.get_running_loop()
    while call.status == Status.DEFERRED:
        turn = loop.create_future()
        loop.call_soon(resolve, turn)
        await turn
    return call.wait()
