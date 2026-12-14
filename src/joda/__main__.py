"""`python -m joda`: the same as the `joda` command; how the Dashboard starts commands (ADR 0015)."""

import sys

from joda.cli import main

sys.exit(main())
