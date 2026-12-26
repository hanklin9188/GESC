"""Verify the small attention matrix in the architecture diagram on CPU."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import torch

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "v2"), str(root)]
from v4.engine import choose

cells = {
    c.get("id"): c.get("value")
    for c in ET.parse(root / "figures/architecture-v4.drawio").iter("mxCell")
}
p = torch.tensor([[[float(cells[f"p{i}-{j}"]) for j in range(5)] for i in range(3)]])
torch.testing.assert_close(p.sum(-1), torch.ones(1, 3))
for balanced, name, index in [(False, "A", 1), (True, "B", 2)]:
    ids = choose(p, 3, 1, 1, balanced)
    assert ids.tolist() == [[0, index, 4]]
    missing = 1 - p[:, :, ids[0]].sum(-1)
    loss = missing.square().mean().item()
    assert f"{loss:.3f}" == cells["val" + name]
    print(name, ids.tolist(), f"{loss:.3f}")
