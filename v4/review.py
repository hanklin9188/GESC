"""Copy aggregate reports into a portable directory, excluding jobs and checkpoints."""

import csv, html, shutil, sys
from pathlib import Path


def gather(mode, peer, failed):
    here = Path(__file__).resolve().parents[1]
    dest = here / "results" / "review" / mode
    dest.mkdir(parents=True, exist_ok=True)
    body = [
        '<meta charset="utf-8"><title>Compression studies</title><style>body{font:17px system-ui;color:#16334a;max-width:1120px;margin:5% auto}img{width:100%}a{color:#057672}li{margin:7px}</style>',
        f"<h1>Compression studies · {mode}</h1>",
    ]
    for name, root in [("SpanFuse", Path(peer)), ("KVQuota", here)]:
        src = root / "results" / "v4" / mode
        body.append(f"<h2>{name}</h2>")
        if name in failed or not (src / "index.html").exists():
            body.append(
                "<p>Incomplete. Check run.log before interpreting this study.</p>"
            )
            continue
        section = dest / name
        section.mkdir(exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and f.suffix in (".csv", ".html", ".svg"):
                shutil.copyfile(f, section / f.name)
        body.append(
            f'<p><a href="{name}/index.html">Open report and CSV tables</a></p>'
        )
        if mode == "full":
            with (src / "checks.csv").open() as f:
                checks = list(csv.DictReader(f))
            rejected = [x for x in checks if x["passed"] != "True"]
            body.append(
                f"{len(checks) - len(rejected)} / {len(checks)} checks passed<ul>"
            )
            for x in rejected:
                body.append(
                    "<li>"
                    + html.escape(
                        x["metric"]
                        + "  "
                        + (x["value"] or "unavailable")
                        + "  (target "
                        + x["rule"]
                        + ")"
                    )
                    + "</li>"
                )
            body.append("</ul>")
        body.append(f'<img src="{name}/tps.svg">')
    (dest / "index.html").write_text("".join(body))
    print("Review", dest / "index.html")


if __name__ == "__main__":
    gather(sys.argv[1], sys.argv[2], sys.argv[3:])
