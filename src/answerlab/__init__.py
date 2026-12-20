"""AnswerLab: a small, modular retrieval augmented generation workbench.

The package is organised along the pipeline:

``answerlab.config``      one settings object for the whole run
``answerlab.models``      the data that travels through the pipeline
``answerlab.ingest``      documents in, pages of text out
``answerlab.chunking``    pages in, retrievable chunks out
``answerlab.store``       the on-disk layout of everything above
``answerlab.cli``         the command line entry point
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
