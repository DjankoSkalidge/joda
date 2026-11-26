"""The one error jdas shows the user as-is."""


class JdasError(Exception):
    """A problem the user must fix; the message is shown to them as-is."""
