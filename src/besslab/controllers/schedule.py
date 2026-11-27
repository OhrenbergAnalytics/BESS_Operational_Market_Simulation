"""Baseline dispatch controller: follow the committed grid schedule (spec §10.5 fallback).

The converter setpoint covers the scheduled grid power plus the auxiliary load, so P_grid equals
the schedule whenever the plant can deliver. Reserve signals join here in later steps.
"""
from __future__ import annotations

from besslab.core.config import AssetSpec


class ScheduleFollower:
    name = 'schedule_follower'

    def __init__(self, asset: AssetSpec):
        self.asset = asset

    def setpoint(self, scheduled_grid_mw: float) -> float:
        return scheduled_grid_mw + self.asset.aux_power_mw
