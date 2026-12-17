"""Build the optional Darwin signal sensor for editable and source installs.

The release builds its pure wheel on Linux and adds a signed universal sensor
when retagging for macOS. Local source builds use the same C without needing a
signing identity. Without a compiler the ordinary CPython handler stays in place.
"""

import sys

from setuptools import Extension, setup

setup(
    ext_modules=(
        [Extension("local_operator._siginfo_native", ["packaging/macos/siginfo.c"], optional=True)]
        if sys.platform == "darwin"
        else []
    )
)
