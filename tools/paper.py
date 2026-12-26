import argparse
import csv
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
TEX = FIG / "latex"

PREAMBLE = r"""% Generated from evidence/*.csv by tools/paper.py. No external data needed.
\documentclass[tikz,border=6pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{ink}{HTML}{172B45}
\definecolor{muted}{HTML}{52677E}
\definecolor{grid}{HTML}{DEE5EE}
\definecolor{blue}{HTML}{22568B}
\definecolor{berry}{HTML}{00786E}
\definecolor{ochre}{HTML}{AA5912}
\definecolor{slate}{HTML}{7491AF}
\definecolor{tint}{HTML}{E1F4F0}
\begin{document}
\begin{tikzpicture}[text=ink,font=\small]
"""
END = "\\end{tikzpicture}\n\\end{document}\n"


def rows(filename, **filters):
    with (ROOT / "evidence" / (filename + ".csv")).open() as stream:
        return [
            r
            for r in csv.DictReader(stream)
            if all(r[k] == str(v) for k, v in filters.items())
        ]


def value(filename, field, **filters):
    (r,) = rows(filename, **filters)
    if r.get("status", "ok") != "ok":
        raise ValueError(filters)
    v = float(r[field])
    if not math.isfinite(v):
        raise ValueError(filters)
    return v


def node(x, y, text, opts=""):
    return rf"\node[{opts}] at ({x:.4f},{y:.4f}) {{{text}}};" + "\n"


def heading(x, y, key, text):
    return node(
        x,
        y,
        rf"\textcolor{{berry}}{{\textbf{{({key})}}}}\quad\textbf{{{text}}}",
        r"anchor=west,inner sep=0pt,font=\large",
    )


def bars(names, colors, panels):
    """Shared categorical axis and independent zero-based scales."""
    step = 0.58 if len(names) > 6 else 0.76
    out = ""
    for i, (name, color) in enumerate(zip(names, colors, strict=True)):
        y = -step * i
        if color == "berry":
            out += (
                rf"\fill[tint] (0,{y - step * 0.48}) rectangle (18.4,{y + step * 0.48});"
                + "\n"
            )
            name = r"\textbf{" + name + "}"
        out += node(
            0.03,
            y,
            name,
            "anchor=west,inner sep=0pt,text="
            + ("berry" if color == "berry" else "ink"),
        )
    for j, (title, maxval, ticks, values, digits) in enumerate(panels):
        x = 3.87 + j * 7.4
        w = 5.58
        bottom = -step * (len(names) - 0.45)
        out += heading(x, 0.76, "ab"[j], title)
        for t in ticks:
            u = x + t / maxval * w
            out += rf"\draw[grid,line width=.45pt] ({u},.28) -- ({u},{bottom});" + "\n"
            out += node(u, bottom - 0.27, str(t), r"text=muted,font=\footnotesize")
        for i, (v, c) in enumerate(zip(values, colors, strict=True)):
            if not 0 <= v <= maxval:
                raise ValueError((title, v))
            y = -step * i
            u = x + w * v / maxval
            out += rf"\fill[{c}] ({x},{y - 0.155}) rectangle ({u},{y + 0.155});" + "\n"
            text = f"{v:.{digits}f}"
            if c == "berry":
                text = r"\textbf{" + text + "}"
            out += node(
                u + 0.12,
                y,
                text,
                "anchor=west,inner sep=0pt,text="
                + ("berry" if c == "berry" else "ink"),
            )
    return out


def figures():
    def speeds(metric):
        return [
            value("v3/speed", metric, method=m, batch=8, tokens=128)
            for m in ["biased", "mass", "snap"]
        ]

    yield (
        "measured-v3",
        bars(
            ["Full Triton", "Mass", "Snap"],
            ["slate", "blue", "berry"],
            [
                (
                    "Decode (tokens/s)",
                    550,
                    [0, 125, 250, 375, 500],
                    speeds("decode_tps"),
                    2,
                ),
                ("End to end (tokens/s)", 120, [0, 30, 60, 90, 120], speeds("tps"), 2),
            ],
        ),
    )
    data = rows("v3/dimension")
    assert len(data) == 28 and sum(int(r["slots"]) for r in data) == 56448
    body = ""
    for j, (field, title, limits, style) in enumerate(
        [
            (
                "dimension",
                r"Effective dimension $d$",
                "ymin=1.5,ymax=5,ytick={2,3,4,5}",
                "blue,thick,mark=*,mark size=1.9pt",
            ),
            (
                "slots",
                r"KV slots per head",
                r"ymin=1300,ymax=2700,ytick={1512,2016,2520},yticklabel style={/pgf/number format/1000 sep={}},xlabel={Transformer layer}",
                "berry,thick,const plot mark right,mark=square*,mark size=1.9pt",
            ),
        ]
    ):
        y = -3.95 * j
        body += heading(0, y + 2.96, "ab"[j], title)
        body += (
            rf"""\begin{{axis}}[at={{(1.2cm,{y}cm)}},anchor=south west,width=16.8cm,height=2.43cm,scale only axis,
            axis lines=left,axis line style={{muted,-}},tick style={{draw=none}},grid=major,grid style={{grid}},
            xmin=.6,xmax=28.4,xtick={{1,4,8,12,16,20,24,28}},{limits}]
        \addplot[{style}] coordinates """
            + "{"
            + " ".join(f"({r['layer']},{float(r[field]):.6f})" for r in data)
            + "};\n\\end{axis}\n"
        )
    yield "geometry", body
    probe = json.loads((ROOT / "evidence/direct-probes.json").read_text())
    body = heading(
        0, 4.6, "a", r"Layer 1 $\cdot$ held-out attention error ($10^{-3}$ MSE)"
    )
    body += (
        r"""\begin{axis}[width=16.6cm,height=4cm,scale only axis,axis lines=left,axis line style={muted,-},
    ymajorgrids,grid style={grid},xmin=0.5,xmax=6.5,ymin=0.5,xtick={1,...,6},xlabel={Pilot document},
    legend style={draw=none,at={(1,.99)},anchor=north east,legend columns=3},ymax="""
        + str(max(max(r["heldout"]) for r in probe["rows"]) * 1300)
        + " ]\n"
    )
    for i, style in enumerate(
        ["slate,mark=triangle*", "blue,mark=square*", "berry,mark=*"]
    ):
        body += (
            rf"\addplot[only marks,mark size=2.5pt,{style}] coordinates "
            + "{"
            + " ".join(
                f"({k + (i - 1) * 0.10:.1f},{1000 * r['heldout'][i]:.6f})"
                for k, r in enumerate(probe["rows"], 1)
            )
            + "};\n"
        )
    yield (
        "diagnostics",
        body + r"\legend{" + "Mass,V4,Direct" + "}\n\\end{axis}\n",
    )
    s = [
        value(
            "speed",
            field,
            T=8064,
            batch=1,
            graph=True,
            method="biased" if k == 1 else "dual",
            mode="B" if k == 1 else "A",
            ratio=k,
        )
        for k in [1, 4, 8]
        for field in ["tps", "decode_tps"]
    ]
    body = heading(0, 4.8, "a", "Throughput (tokens/s)") + heading(
        9.4, 4.8, "b", r"Perplexity increase (\%)"
    )
    for j in [0, 1]:
        body += rf"""\begin{{axis}}[at={{({0.8 + j * 9.5}cm,0)}},anchor=south west,width=7.45cm,height=4.15cm,scale only axis,
        xmin=.5,xmax=3.5,xtick={{1,2,3}},xticklabels={{Full,Dual $4\times$,Dual $8\times$}},axis lines=left,
        axis line style={{muted,-}},ymajorgrids,grid style={{grid}},legend style={{draw=none,at={{(.03,.98)}},anchor=north west,legend columns=2}},"""
        if not j:
            body += "ybar,bar width=15pt,ymin=0,ymax=110]\n"
            for i, c in enumerate(["blue", "berry"]):
                body += (
                    rf"\addplot[fill={c},draw=none] coordinates "
                    + "{"
                    + " ".join(f"({k + 1},{v:.4f})" for k, v in enumerate(s[i::2]))
                    + "};\n"
                )
            body += r"\legend{End to end,Decode}"
        else:
            body += r"""ymin=-.6,ymax=12]
            \addplot[berry,dashed,thick] coordinates {(.5,.5)(3.5,.5)};
            \addlegendentry{0.5\% budget}
            \addplot[blue,only marks,mark=*,thick,error bars/.cd,y dir=both,y explicit] coordinates {(1,0) """
            for i, k in enumerate([4, 8]):
                v, l, h = [
                    value("quality", f, T=8064, method="dual", mode="A", ratio=k)
                    for f in ["delta_pct", "lo_pct", "hi_pct"]
                ]
                body += f"({i + 2},{v}) += (0,{h - v}) -= (0,{v - l}) "
            body += "};"
        body += "\n\\end{axis}\n"
    yield "results", body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex-only", action="store_true")
    args = parser.parse_args()
    TEX.mkdir(parents=True, exist_ok=True)
    for name, body in figures():
        tex = TEX / (name + ".tex")
        tex.write_text(PREAMBLE + body + END)
        if args.tex_only:
            continue
        import pymupdf

        with tempfile.TemporaryDirectory() as d:
            if shutil.which("tectonic"):
                cmd = ["tectonic", "--outdir", d, str(tex)]
            else:
                cmd = [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-output-directory",
                    d,
                    str(tex),
                ]
            subprocess.run(cmd, check=True)
            pdf = Path(d) / (name + ".pdf")
            with pymupdf.open(pdf) as doc:
                assert len(doc) == 1
                doc[0].get_pixmap(dpi=300, alpha=False).save(FIG / (name + ".png"))
            shutil.copyfile(pdf, tex.with_suffix(".pdf"))
        print("Rendered", name, flush=True)


if __name__ == "__main__":
    main()
