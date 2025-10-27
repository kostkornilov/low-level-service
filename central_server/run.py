#!/usr/bin/env python3
"""
Точка входа для центрального сервера
"""

from loguru import logger
from app import create_app
app = create_app()

if __name__ == "__main__":
    app.run(debug=True)