"""Write every section's macros."""

import importlib

from aibenefits.report.latex_macros import SECTIONS


def main():
    """Run each section's macros module."""
    for section in SECTIONS:
        importlib.import_module(f"aibenefits.report.latex_macros.{section}").main()


if __name__ == "__main__":
    main()
