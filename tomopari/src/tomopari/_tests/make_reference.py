"""Write ``reference.npz``, the outputs that ``test_processors`` compares with.

The file in the repository was made with the code before the speed-up
(commit d1dbeaf9). Run this again only when a change of the output is intended:

    python make_reference.py  (on a machine with a GPU)
"""

from pathlib import Path

import numpy as np
from phantom import CASES, reconstruct

if __name__ == "__main__":
    outputs = {name: np.asarray(reconstruct(name), dtype=np.float32) for name in CASES}
    np.savez_compressed(Path(__file__).with_name("reference.npz"), **outputs)
    print({name: value.shape for name, value in outputs.items()})
