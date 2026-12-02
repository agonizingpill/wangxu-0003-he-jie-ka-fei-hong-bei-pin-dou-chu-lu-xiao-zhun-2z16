"""Pytest bootstrap for the backend tree.

The application's core.config requires deployment environment variables at
import time.  Tests for the offline study are pure-Python and do not need a
database, but several domain modules import core.access -> core.config, so
provide local-only defaults before collection.  Real connections are only
opened when a test/CLI asks for them.
"""
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

_DEFAULTS = {
    "PROJECT_ID": "wangxu-0003",
    "DATABASE_URL": "postgresql://wangxu:wangxu-local-only@127.0.0.1:17922/wangxu",
    "REDIS_URL": "redis://127.0.0.1:6379/0",
    "JWT_SECRET": "local-demo-change-this-jwt-key-at-deployment",
    "SEED_DEMO": "false",
}
for key, value in _DEFAULTS.items():
    os.environ.setdefault(key, value)
