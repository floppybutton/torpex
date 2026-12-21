"""Simulation package.

Public API
----------
* :func:`sim.engine.run`
* :class:`config.config_manager.ConfigManager`
"""

from .engine import run
from config.config_manager import ConfigManager

__all__ = ["run", "ConfigManager"]