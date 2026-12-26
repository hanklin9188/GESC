"""Self-contained SVG with selectable text. No browser dependencies."""

from pathlib import Path


def draw(dest):
    blocks = [
        (
            "01",
            "Static geometry",
            "Frozen Q weights + norm",
            "Spin-2 metric per query head",
            "Layer budget from spectrum",
        ),
        (
            "02",
            "Chunked prefill",
            "Post-RoPE K + high-band pre-K",
            "FWHT + four routing bits",
            "Balanced tiles up to 256 rows",
        ),
        (
            "03",
            "Tile compaction",
            "Gray order + bitonic sort",
            "Bennett mass allocation",
            "Weighted K, V, n and E",
        ),
        (
            "04",
            "Fixed decode",
            "Per-head log n + log cosh σ",
            "Optional INT8 or FP8 packing",
            "Graph replay + exact suffix",
        ),
    ]
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 252" font-family="DejaVu Sans, sans-serif"><rect width="1220" height="252" rx="12" fill="#f3f7f9"/>'
    ]
    for j, (num, title, *lines) in enumerate(blocks):
        x = 14 + 303 * j
        c = ["#34597d", "#006b63", "#006b63", "#824423"][j]
        body.append(
            f'<g transform="translate({x} 18)"><rect width="280" height="161" rx="9" fill="white" stroke="#d4e2e9"/><text x="14" y="25" font-size="13" fill="{c}">{num}</text><text x="14" y="55" font-size="20" font-weight="bold" fill="{c}">{title}</text>'
        )
        for i, s in enumerate(lines):
            body.append(
                f'<text x="14" y="{86 + i * 26}" fill="#243e55" font-size="14">{s}</text>'
            )
        if j < 3:
            body.append(
                '<path d="M281 81 h17 l-6 -5 m6 5 l-6 5" fill="none" stroke="#597289" stroke-width="2"/>'
            )
        body.append("</g>")
    body.append(
        '<path d="M760 179 v23 H457 v-21 l-5 7 m5 -7 l5 7" stroke="#006b63" stroke-width="2" fill="none"/><text x="608" y="232" text-anchor="middle" font-size="15" fill="#006b63">Next chunk · retain moments and the exact local window</text></svg>'
    )
    Path(dest).write_text("".join(body))


if __name__ == "__main__":
    draw("docs/architecture.svg")
