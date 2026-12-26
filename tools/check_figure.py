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
    v = torch.tensor([0.0, 1.0, -1.0, 0.0, 0.0]).view(1, 5, 1)
    w = p.index_select(-1, ids[0])
    y = (w / w.sum(-1, keepdim=True)) @ v[:, ids[0]]
    loss = (y - p @ v).square().mean().item()
    assert f"{loss:.3f}" == cells["val" + name]
    print(name, ids.tolist(), f"{loss:.3f}")
assert choose(p, 3, 1, 1, values=v).tolist() == [[0, 1, 4]]
