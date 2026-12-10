# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "op-engine==0.10.1", "op-system==0.12.0",
#   "jax==0.12.1", "numpy==2.5.4", "scipy==1.18.1",
# ]
# ///
"""Run the existing independent controls against the current released core pair.

The historical qualifier keeps its original dependency pins and default pair.
This recipe uses the same controls, not a copied numerical implementation.
"""

from qualify_released_stack import main

if __name__ == "__main__":
    main(release_pair=("0.10.1", "0.12.0"))
