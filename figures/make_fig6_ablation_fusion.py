import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ablation_data = {
    "CRISafe (three views, concat)": 0.5313,
    "w/o PAM view": 0.5024,
    "w/o Run view (RNA-FM + PAM)": 0.2765,
    "w/o RNA-FM view (Run + PAM)": 0.1772,
    "RNA-FM view only": 0.2957,
    "Run view only": 0.2949,
    "PAM view only": 0.0592,
    "PAM correspondences shuffled": 0.1389,
}
fusion_data = {
    "Cross-attention gated fusion": 0.4452,
    "Cross-attention gated fusion + learnable run view": 0.5180,
    "Simple concatenation (CRISafe)": 0.5313,
}
ablation_labels = ["CRISafe (three views,\nconcat)","w/o PAM view","w/o Run view\n(RNA-FM + PAM)",
 "w/o RNA-FM view\n(Run + PAM)","RNA-FM view only","Run view only","PAM view only",
 "PAM correspondences\nshuffled"]
fusion_labels = ["Cross-attention\ngated fusion","Cross-attention\ngated fusion +\nlearnable run view",
 "Simple\nconcatenation\n(CRISafe)"]
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Nimbus Sans"],"font.size":7,
 "axes.labelsize":7.5,"xtick.labelsize":7,"ytick.labelsize":7,"pdf.fonttype":42,"ps.fonttype":42,"axes.linewidth":0.6})
COLOR_HIGHLIGHT="#B23A48"; COLOR_NEUTRAL="#91A1AD"; COLOR_NEGATIVE="#4B5661"
COLOR_UNSELECTED="#EEF2F5"; COLOR_EDGE="#84939E"; COLOR_TEXT="#26313A"; COLOR_AXIS="#45515B"; COLOR_GRID="#E9EDF0"
fig=plt.figure(figsize=(7,3.2),facecolor="white")
ax_a=fig.add_axes([0.215,0.20,0.335,0.73]); ax_b=fig.add_axes([0.660,0.20,0.300,0.73])
av=list(ablation_data.values()); a_y=np.array([0.,1.,2.,3.,4.35,5.35,6.35,7.70])
for y0,y1,c in [(-0.42,0.42,"#FDF7F7"),(0.58,3.42,"#FAFBFC"),(3.93,6.77,"#FAFBFC"),(7.28,8.12,"#F7F8FA")]:
    ax_a.axhspan(y0,y1,facecolor=c,edgecolor="none",zorder=0)
colors=[COLOR_HIGHLIGHT]+[COLOR_NEUTRAL]*6+[COLOR_NEGATIVE]
ax_a.set_axisbelow(True); ax_a.grid(axis="x",color=COLOR_GRID,linewidth=0.45,zorder=0)
ax_a.barh(a_y,av,height=0.62,color=colors,edgecolor="none",zorder=3)
for y,v in zip(a_y,av):
    ax_a.annotate(f"{v:.4f}",xy=(v,y),xytext=(2,0),textcoords="offset points",ha="left",va="center",fontsize=7,color=COLOR_TEXT,annotation_clip=False)
ax_a.set_yticks(a_y,labels=ablation_labels); ax_a.set_xlim(0,.60); ax_a.set_ylim(8.15,-.50)
ax_a.set_xticks(np.arange(0,.61,.10)); ax_a.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
ax_a.set_xlabel("AUPRC",labelpad=3)
ax_a.text(-0.005,1.025,"(a)",transform=ax_a.transAxes,ha="left",va="bottom",fontsize=8,fontweight="bold",color="#202830")
fv=list(fusion_data.values()); b_y=np.array([0.,1.2,2.4]); X_MIN=0.40
ax_b.set_axisbelow(True); ax_b.grid(axis="x",color="#EEF1F3",linewidth=0.40,zorder=0)
for yy, vv, sel in zip(b_y, fv, [False, False, True]):
    ax_b.plot([X_MIN, vv], [yy, yy], color="#C9D2D9" if not sel else "#E8B4B8",
              lw=1.0, zorder=2, solid_capstyle="butt")
    ax_b.plot([vv], [yy], marker="o", ms=6.5,
              mfc=COLOR_HIGHLIGHT if sel else "white",
              mec=COLOR_HIGHLIGHT if sel else COLOR_EDGE,
              mew=1.1, zorder=4)
for y,v in zip(b_y,fv):
    ax_b.annotate(f"{v:.4f}", xy=(v,y), xytext=(6,0), textcoords="offset points",
                  ha="left", va="center", fontsize=7, color=COLOR_TEXT, annotation_clip=False)
ax_b.set_yticks(b_y,labels=fusion_labels); ax_b.set_xlim(.40,.545); ax_b.set_ylim(2.95,-.55)
ax_b.set_xticks([.40,.44,.48,.52,.56]); ax_b.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax_b.set_xlabel("AUPRC (axis starts at 0.40)",labelpad=3)
ax_b.text(-0.005,1.025,"(b)",transform=ax_b.transAxes,ha="left",va="bottom",fontsize=8,fontweight="bold",color="#202830")
for ax in (ax_a,ax_b):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for s in ("left","bottom"): ax.spines[s].set_linewidth(0.6); ax.spines[s].set_color(COLOR_AXIS)
    ax.tick_params(axis="both",which="major",width=0.6,length=2.5,color=COLOR_AXIS,labelcolor=COLOR_TEXT,pad=3)
    ax.tick_params(axis="y",length=0,pad=4)
    for t in ax.get_yticklabels(): t.set_fontsize(7); t.set_color(COLOR_TEXT)
    for t in ax.get_xticklabels(): t.set_fontsize(7); t.set_color(COLOR_TEXT)
OUT=__import__("pathlib").Path(__file__).resolve().parent/"output"
OUT.mkdir(parents=True,exist_ok=True)
fig.savefig(OUT/"fig6_ablation_fusion.pdf",format="pdf",facecolor="white")
fig.savefig(OUT/"fig6_ablation_fusion.png",format="png",dpi=600,facecolor="white")
print("ok")
