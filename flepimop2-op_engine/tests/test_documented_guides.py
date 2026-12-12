# flepimop2-op_engine: Operator-Partitioned Engine Provider for flepimop2
# Copyright (C) 2026  Joshua Macdonald, Carl Pearson, Timothy Willard
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Run actual complete provider README examples in the provider environment."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("index", [3, 4])
def test_complete_provider_readme(index: int) -> None:
    """Actual renewal and absorbing-age sources keep their count-state contracts."""
    pytest.importorskip("flepimop2.system.op_system")
    blocks = re.findall(
        r"```python\n(.*?)\n```", (ROOT / "README.md").read_text(), re.DOTALL
    )
    namespace: dict[str, Any] = {}
    exec(blocks[index], namespace)  # noqa: S102 -- trusted repository README
    history = namespace["history"]
    np.testing.assert_array_equal(
        history[:, 0], [0.0, 0.25, 0.5, 1.0] if index == 3 else [0.0, 0.5, 1.0, 2.0]
    )
    states = history[:, 1:]
    assert np.all(states >= 0)
    assert np.all(states == np.floor(states))
    if index == 3:
        assert np.all(np.diff(namespace["departures"]) >= 0)
        assert namespace["living_total"][0] == 20
    else:
        assert namespace["remaining"][0] == 20
        assert np.all(np.diff(namespace["remaining"]) <= 0)
