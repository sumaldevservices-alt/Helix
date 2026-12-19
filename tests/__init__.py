# Tests for Helix.

import os

# Tests must never touch the network: disable the passive GitHub update check.
os.environ.setdefault("HELIX_UPDATE_CHECK", "0")
