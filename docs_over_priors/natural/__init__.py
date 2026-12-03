"""The natural update slice: EVALUATION ONLY, never training data.

Its items are built from real changelog entries of the Python standard library
(What's New in Python 3.12, 3.13 and 3.14, and "Changed in version" notes of the library
reference), each run against a trusted shim that emulates the newer release on Python 3.12;
a change of 3.12 itself runs on the interpreter unpatched. No row of this slice may enter a
training set, a filter for one, or a calibration of the generator: it measures transfer to
real API changes.
"""
