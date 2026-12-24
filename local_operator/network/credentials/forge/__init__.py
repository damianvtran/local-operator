"""Forge workers: git and merge requests run on the owner device as a bot account.

A device that holds a bot's credential (the owner) runs a short allowlist of operations
for a device it switched the worker on for (the borrower). The credential, anything minted
from it and the name it is stored under never leave the owner. Stdlib only at import, like
the rest of ``network.credentials``.
"""
