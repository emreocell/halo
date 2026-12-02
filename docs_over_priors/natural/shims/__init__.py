"""Trusted shims, one module per real standard-library change, each emulating the newer release on Python 3.12.

A shim module's whole source is an item's `shim_source`: the sandbox runner executes
it before candidate code and applies its `_FACADE_PATCHES` to the module views the
candidate imports, the mechanism of the in-place presentation. Every shim is
self-contained (standard-library imports only) so its source runs on its own.
"""
