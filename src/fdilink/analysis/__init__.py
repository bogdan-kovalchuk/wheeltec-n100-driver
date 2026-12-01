"""Data-quality analysis of capture files (needs the ``analysis`` extra: NumPy, matplotlib).

Numerical modules (``integrity``, ``noise``, ``allan``, ``heading``) take arrays and return
dataclasses. ``load`` reads a capture file, ``report`` and ``plots`` write the report. Nothing
here is imported by ``fdilink`` itself, so the driver works without NumPy.
"""
