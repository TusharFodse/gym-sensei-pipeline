"""Stage name -> implementation. The stage graph itself lives in each stage's StageResult.next."""
from __future__ import annotations

import importlib
from typing import Callable

from gym_sensei.pipeline.context import StageContext, StageResult

STAGES = {
    "reel_script": "gym_sensei.pipeline.stages.reel:run_script",
    "reel_check": "gym_sensei.pipeline.stages.reel:run_check",
    "reel_assets": "gym_sensei.pipeline.stages.reel:run_assets",
    "reel_render": "gym_sensei.pipeline.stages.reel:run_render",
    "verify_output": "gym_sensei.pipeline.stages.verify:run_verify_output",
}


def resolve(stage: str) -> Callable[[StageContext], StageResult]:
    mod, fn = STAGES[stage].split(":")
    return getattr(importlib.import_module(mod), fn)
