"""
API module for Action-Inaction Intelligence System
Provides REST endpoints for model predictions
"""

from .app import app, run_api

__all__ = ['app', 'run_api']