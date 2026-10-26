import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results.json")))
pol = [("lru","LRU (vLLM default)","#2a78d6","-","o"),("gd","Cost-only GD","#1baf7a","-","s"),
       ("cape","CAPE (cost×freq, leaf-only)","#eb6834","-","D"),("belady","Belady (oracle ref.)","#8a8985","--","")]
plt.rcParams.update({"font.size":12,"font.family":"DejaVu Sans"})
fig, axs = plt.subplots(1,2,figsize=(11,4.2),sharey=False)
for ax,(tr,title) in zip(axs,[("conversation_trace","Mooncake conversation trace"),("toolagent_trace","Mooncake tool-agent trace")]):
    rows=[r for r in R if r["trace"]==tr]; x=[r["cap"] for r in rows]
    for k,lab,c,ls,m in pol:
        ax.plot(x,[100*r[k+"_cmp"] for r in rows],ls,color=c,lw=2,marker=m or None,ms=7,label=lab)
    ax.set_xscale("log",base=2); ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x])
    ax.set_title(title,fontsize=13,color="#0b0b0b"); ax.set_xlabel("cache capacity (512-token blocks)",color="#52514e")
    ax.grid(axis="y",color="#e4e3df"); [s.set_visible(False) for s in (ax.spines["top"],ax.spines["right"])]
    ax.spines["left"].set_color("#b5b4ae"); ax.spines["bottom"].set_color("#b5b4ae"); ax.tick_params(colors="#52514e")
axs[0].set_ylabel("prefill compute saved (%)",color="#52514e")
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="upper center",ncol=4,frameon=False,fontsize=11)
fig.tight_layout(rect=(0,0,1,0.9)); fig.savefig(os.path.join(HERE, "prelim.png"),dpi=200,facecolor="white")
