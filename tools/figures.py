"""Regenerate README figures from the included evidence, without a GPU."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parents[1]
out = root / "figures"
out.mkdir(exist_ok=True)
ink, teal, blue, orange = "#162d49", "#00796e", "#375dba", "#ba5520"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink,
                     "ytick.color": ink, "font.size": 12, "svg.hashsalt": "paper"})

def rows(name):
    with (root / "evidence" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))

def architecture(stages):
    fig, ax = plt.subplots(figsize=(13, 2.05))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 13), ylim=(0, 2.05))
    ax.axis("off")
    for i, (title, a, b) in enumerate(stages):
        x = .12 + i * 3.29
        color = [blue, teal, teal, orange][i]
        ax.add_patch(FancyBboxPatch((x,.13), 2.86, 1.78, boxstyle="round,pad=0.02,rounding_size=.12",
                                    fc=color+"0D", ec=color+"70"))
        for y, label, size, c in [(1.60, f"0{i+1}",10,color),(1.21,title,14,ink),(.75,a,12,ink),(.40,b,12,ink)]:
            ax.text(x+.16,y,label,fontsize=size,color=c,weight="bold" if y>1 else "normal",va="center")
        if i < 3:
            ax.annotate("", (x+3.28,1), (x+2.87,1), arrowprops=dict(arrowstyle="->",color=ink,lw=1.6))
    fig.savefig(out/"architecture.svg",metadata={"Date":None})
    plt.close(fig)

def panel(ax, title, axis="y"):
    ax.set_title(title, loc="left", pad=16, weight="bold", fontsize=15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis=axis,color="#dfe6ef")
    ax.set_axisbelow(True)

def save(fig):
    fig.savefig(out/"results.png", dpi=180, bbox_inches="tight", pad_inches=.3)

architecture([("Observe", "Recent queries", "Per-layer KV history"),
              ("Score merges", "Tree of KV groups", "Local error bounds"),
              ("Allocate slots", "Exact DP or dual", "Fixed token budget"),
              ("Run attention", "Weighted summaries", "Log-count correction")])
speed={int(r["ratio"]):r for r in rows("speed") if r["graph"]=="True" and r["T"]=="8064"
       and r["batch"]=="1" and (r["method"]=="biased" or (r["method"]=="dual" and r["mode"]=="A"))}
quality={int(r["ratio"]):r for r in rows("quality") if r["T"]=="8064" and r["method"]=="dual" and r["mode"]=="A"}
fig,(a,b)=plt.subplots(1,2,figsize=(12,4),gridspec_kw={"wspace":.27})
panel(a,"A    Throughput  /  tokens per second")
panel(b,"B    Perplexity increase  /  %")
for i,k in enumerate([1,4,8]):
    for offset,col,c,name in [(-.18,"tps",blue,"End to end"),(.18,"decode_tps",teal,"Decode")]:
        v=float(speed[k][col])
        a.bar(i+offset,v,.34,color=c,label=name if i==0 else None)
        a.text(i+offset,v+2,f"{v:.1f}",ha="center",fontsize=11)
    if i:
        v,lo,hi=[float(quality[k][col]) for col in ("delta_pct","lo_pct","hi_pct")]
        b.errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt="o",capsize=6,color=orange,ms=9,lw=2)
        b.text(i+.10,v,f"+{v:.2f}",va="center",color=orange,weight="bold")
b.scatter([0],[0],color=ink)
b.axhline(.5,ls="--",color=teal,label="0.5% quality budget")
for ax in (a,b):
    ax.set(xticks=[0,1,2],xticklabels=["Full","Dual 4×","Dual 8×"],xlim=(-.5,2.58))
    ax.legend(frameon=False,loc="upper left",fontsize=11)
a.set_ylim(0,99)
b.set_ylim(-.5,11.5)
save(fig)
