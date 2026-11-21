"""`python -m jdas`: the same as the `jdas` command; how the Dashboard starts commands (ADR 0015)."""

import sys

from jdas.cli import main

sys.exit(main())
