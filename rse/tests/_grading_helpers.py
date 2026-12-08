"""Stand-in graders for the hard-timeout worker tests (imported by the spawned worker, so module-level functions)."""
from rse.grading import ParserException


def parser_boom(text, reference):
    raise ParserException("LaTeX parse failed (stand-in)")


def wrong(text, reference):
    return 0


def right(text, reference):
    return 1


def crash(text, reference):
    raise RuntimeError("grader bug (stand-in)")
