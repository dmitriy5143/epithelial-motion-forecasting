"""Render S1 Data figure sets 1–4 (manuscript Figs 2–5). For all six use build_figures.py."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
from matplotlib.text import Text
from PIL import Image
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="New directory for the four figures and their numerical metadata")
parser.add_argument("--font", help="Installed font family (default: Arial when available, otherwise DejaVu Sans)")
args = parser.parse_args()
repo = ROOT
output = args.output.resolve()
font = args.font or ("Arial" if "Arial" in font_manager.get_font_names() else "DejaVu Sans")
try:
    font_manager.findfont(font, fallback_to_default=False)
except ValueError:
    parser.error(f"Cannot find font family {font!r}. Omit --font to use the default.")
output.mkdir(parents=True, exist_ok=False)
print(f"Drawing the figures with {font}.")
sources = {}
captions = {}
navy, teal, ochre = "#24445C", "#007873", "#A65027"
grey, pale, ink = "#707E85", "#B7C9C8", "#20313D"
plt.rcParams.update({"font.family":font,"font.size":9.2,"axes.labelsize":9.2,
                     "axes.titlesize":10.5,"axes.titleweight":"bold","axes.labelcolor":ink,
                     "axes.edgecolor":"#70818B","xtick.color":ink,"ytick.color":ink,"text.color":ink,
                     "axes.linewidth":0.65,"xtick.major.width":0.6,"ytick.major.width":0.6,
                     "legend.fontsize":8,"legend.frameon":False,"figure.facecolor":"white",
                     "savefig.facecolor":"white","axes.spines.top":False,"axes.spines.right":False})

def table(rel):
    f=repo/rel
    sources[rel]=hashlib.sha256(f.read_bytes()).hexdigest()
    return pd.read_csv(f)

def paperfig(height):
    return plt.figure(figsize=(6.3,height),dpi=150)

def frame(ax, orientation="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=orientation,color="#E1E6E9",lw=.55)
    ax.tick_params(length=2.5,pad=4)

def title(ax,tag,txt):
    ax.set_title(tag+"   "+txt,loc="left",pad=10)

def save(fig,num,name,caption,inputs):
    fig.canvas.draw()
    for label in fig.findobj(Text):
        if label.get_visible() and label.get_text():
            assert 8 <= label.get_fontsize() <= 12, (label.get_text(), label.get_fontsize())
    png = output / f"fig{num}.png"
    fig.savefig(png, dpi=450)
    with Image.open(png) as src:
        fig_rgb = src.convert("RGB")
        fig_rgb.save(output / f"Fig{num}.tif", dpi=(450,450), compression="tiff_lzw")
    plt.close(fig)
    captions[f"fig{num}"]={"file":f"fig{num}.png","title":name,"caption":caption,"source_tables":inputs}

edge_rel="study/results/historical/edge_macro.csv"
dcis_rel="study/results/historical/dcis_by_biological_repeat.csv"
edge=table(edge_rel).set_index("method").macro
dcis=table(dcis_rel).set_index("repeat")
fig=paperfig(3.05)
gs=fig.add_gridspec(1,2,left=.195,right=.981,bottom=.205,top=.83,width_ratios=[1.15,1.06],wspace=.49)
a,b=fig.add_subplot(gs[0]),fig.add_subplot(gs[1])
title(a,"A","MDCK free edge")
keys=["proposal","ridge_continuous","mean64","validation_selected_selector","oracle64","random_oracle64"]
y=np.array([5.55,4.55,3.55,2.55,1.25,.25])
colors=[navy]*4+[ochre]*2
for k,z,c in zip(keys,y,colors):
    v=edge[k];a.barh(z,v,color=c,height=.55,zorder=2)
    a.text(v+.45,z,f"{v:.2f}",va="center",fontsize=8.1)
a.set_yticks(y,["Reference","Continuous fit","Ensemble mean","Selected candidate","Closest, directed","Closest, rotated"])
a.tick_params(axis="y",length=0);a.set_ylim(-.4,6.15);a.set_xlim(0,26.5);a.set_xticks([0,10,20]);a.axhline(1.95,color="#ABB6BC",ls=":",lw=.7)
a.set_xlabel("Endpoint RMSE (px)");a.spines["left"].set_visible(False);frame(a,"x");a.tick_params(axis="y",length=0)
title(b,"B","DCIS.COM")
offset=.242;xx=np.array([0,1.12])
for j,(k,label,c) in enumerate([("source_proposal","Reference",navy),("validation_chosen_continuous","Continuous fit",teal),("validation_chosen_selector","Closest to continuous fit",ochre)]):
    b.bar(xx+(j-1)*offset,dcis.loc[["R2","R3"],k],width=offset*.88,color=c,label=label)
b.set_xticks(xx,["Repeat 2","Repeat 3"]);b.set_ylabel("Endpoint RMSE (px)",labelpad=2);b.set_ylim(0,50);b.set_yticks([0,10,20,30,40]);frame(b)
b.legend(loc="upper left",fontsize=8.25,borderaxespad=0.02,labelspacing=.20,handlelength=.86,handletextpad=.25)
save(fig,1,"Endpoint errors for individual cell forecasts.",
     "A. Six-interval forecasts for cells at the free edge of expanding MDCK monolayers. Navy bars show forecasts issued before observing the endpoint. Orange bars show the closest of 64 candidates to the observed endpoint, using either the generated directions or random directions with the same correction lengths. The three previously examined recordings have equal weight. B. DCIS.COM cells in two biological repeats. The rule fitted on repeat 1 produced a continuous forecast. The orange bar shows the error of the candidate closest to this forecast, chosen before the endpoint was observed. Twelve of 39 fields in repeat 2 had previously been analysed. In both panels, root mean squared error (RMSE) measures the endpoint displacement error in the native coordinate units of each dataset.",[edge_rel,dcis_rel])

contr_rel="study/results/historical/physics_velocity_contrasts.csv"
functional_rel="study/results/historical/functional_macro.csv"
contr=table(contr_rel);functional=table(functional_rel).iloc[0]
fig=paperfig(2.95);gs=fig.add_gridspec(1,2,left=.11,right=.985,top=.82,bottom=.255,wspace=.43,width_ratios=[1.17,.92])
a,b=fig.add_subplot(gs[0]),fig.add_subplot(gs[1])
title(a,"A","Local velocity forecast")
x=[0,1,2];order=[1,0,2]
for xx,i in zip(x,order):
    r=contr.iloc[i];v=r.mean_paired_gain_pct
    a.errorbar(xx,v,[[v-r.lower_pct],[r.upper_pct-v]],fmt="o",ms=6,capsize=3,lw=1.4,color=[navy,teal,ochre][xx])
a.set_xticks(x,["Memory vs.\npersistence","Spatial vs.\npersistence","Spatial vs.\nmemory"],fontsize=8.25)
a.set_ylabel("Paired RMSE reduction (%)");a.axhline(0,color=grey,linestyle=":",lw=.8);a.set_xlim(-.45,2.45);a.set_ylim(-1.1,11.);a.set_yticks([0,2,4,6,8,10]);frame(a)
title(b,"B","Model functional")
vals=[functional.model_pct,functional.observed_pct,functional.shifted_pct]
for i,(v,c) in enumerate(zip(vals,[teal,navy,grey])):
    b.bar(i,v,width=.57,color=c)
    b.text(i,v+2.1,f"{v:.1f}",ha="center",va="bottom",fontsize=8.2)
b.set_xticks([0,1,2],["Model\nupdates","Observed\nsteps","Time-\nshifted"],fontsize=8.25)
b.set_ylabel("Decreases (%)");b.set_yticks([0,25,50,75,100]);b.set_ylim(0,113);frame(b)
save(fig,2,"Velocity prediction and the model functional on 22 epithelial islands.",
     "A. Positive values indicate lower component root mean squared error (RMSE) for the first method in each comparison. Persistence predicts that velocity will remain constant. The mean and conditional 95% bootstrap interval are calculated across recordings with predictions held fixed. B. The model functional decreased in all 398 model updates. The fractions for the observed and time-shifted fields were averaged with equal weight per recording. The paired difference between those fractions was 0.97 percentage points (conditional 95% interval −2.05 to 3.97).",[contr_rel,functional_rel])

trans_rel="transfer/manuscript_table.csv";transfer=table(trans_rel).set_index("condition").loc[["Wolf_control","Wolf_stimulated","small","large"]]
models=["persistence","scalar","three_bin","shrink","direct_ridge"]
names=["Persistence","Scalar\nmemory","Three speed\nbins","Single\ncoefficient","Direct\nregression"]
conds=["Wolf control","Wolf stimulated","Heinrich small","Heinrich large"]
fig=paperfig(4.5)
gs=fig.add_gridspec(2,2,left=.209,right=.982,bottom=.16,top=.865,wspace=.39,hspace=.85,height_ratios=[1.06,1.12])
a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1])
title(a,"A","Point forecast error (µm/min)")
vals=transfer[models].to_numpy()
for i,row in enumerate(vals):
    for j,v in enumerate(row):
        best=j==np.argmin(row)
        a.add_patch(plt.Rectangle((j-.47,i-.43),.94,.86,facecolor=("#D7E9E5" if best else "#F2F5F6"),edgecolor=(teal if best else "none"),linewidth=.7))
        a.text(j,i,f"{v:.4f}",ha="center",va="center",fontsize=8.6,color=(teal if best else ink),fontweight="bold" if best else "normal")
a.set_xlim(-.5,4.5);a.set_ylim(3.5,-.5);a.set_yticks(range(4),conds,fontsize=8.0);a.set_xticks(range(5),names,fontsize=8.25);a.tick_params(length=0,pad=3)
for s in a.spines.values():s.set_visible(False)
y=np.arange(4);ret=transfer.oracle_gain_retained_pct.to_numpy()
for i,v in enumerate(ret):
    b.scatter(v,i,color=teal,s=28,zorder=3)
b.axvline(100,color=grey,ls="--",lw=.8);b.set_xlim(98.9,101.1);b.set_xticks([99,100,101]);b.set_yticks(y,conds,fontsize=8.0);b.set_ylim(3.5,-.5);frame(b,"x")
title(b,"B","Candidate coverage");b.set_xlabel("Oracle gain retained (%)",fontsize=8.5)
for idx,label,col,marker in [("corrected_direction_gain_pct","Three-bin centre",teal,"o"),("scalar_direction_gain_pct","Memory centre",ochre,"s")]:
    c.scatter(transfer[idx],y,label=label,color=col,s=27,marker=marker,zorder=3)
c.axvline(0,color=grey,ls="--",lw=.8);c.set_xlim(-2.1,4.15);c.set_xticks([-2,0,2,4]);c.set_yticks(y,[]);c.set_ylim(3.5,-.5);frame(c,"x");c.tick_params(axis="y",length=0)
title(c,"C","Ensemble direction");c.set_xlabel("Energy score reduction (%)",fontsize=8.5)
c.legend(ncol=2,loc="upper right",bbox_to_anchor=(1.0,-.43),borderaxespad=0.,handlelength=.8,columnspacing=1.1,handletextpad=.2,fontsize=8.25)
save(fig,3,"Velocity forecasts on 70 external MDCK recordings.",
     "Wolf contributed one control and one electrically stimulated tissue sampled every 10 min. Heinrich contributed 45 small and 23 large expanding tissues sampled every 20 min. A. Component root mean squared error (RMSE) across the two velocity components in µm/min. The minimum in each condition is outlined. B. Percentage of the gain over scalar memory retained after randomizing correction directions. Gain is measured using the closest of 64 candidates to the observed velocity. Values above 100% indicate a slightly lower error for the randomized ensemble. C. Positive values indicate a lower fair energy score for directed corrections than for randomized corrections at the same expected centre. Points in panels B and C follow the row order in panel A. For Heinrich, tissues receive equal weight within a source block and blocks receive equal weight within size. The two Wolf recordings do not estimate a treatment effect.",[trans_rel])

traction_rel="study/results/forecast/traction_macro.csv";scenarios_rel="study/results/historical/mechanical_by_scenario.csv"
tr=table(traction_rel).query("variant=='primary' and measure=='matched'").set_index(["dataset","model"])
sc=table(scenarios_rel)
sensitivity_rel="sensitivity/reference/traction/summary.csv"
sens=table(sensitivity_rel).query("metric == 'matched'").set_index("world").loc[["zero","a2_d1","a2_d2"]]
fig=paperfig(4.72)
a=fig.add_axes([.20,.577,.380,.317])
b=fig.add_axes([.752,.577,.219,.317])
c=fig.add_axes([.20,.126,.380,.233])
ci=fig.add_axes([.645,.126,.334,.233])
order=["persistence","scalar","three_bin","shrink","direct_ridge"]; y=np.arange(len(order))
for i,k in enumerate(order):
    rr=tr.loc["Source",k];v=rr["mean"]
    a.errorbar(v,i-.10,xerr=[[v-rr.recording_boot025],[rr.recording_boot975-v]],fmt="o",ms=4.7,capsize=2.2,color=teal,lw=1.1,zorder=3)
    a.scatter(tr.loc["Bera",k]["mean"],i+.12,color=ochre,marker="D",s=19,zorder=3)
a.axvline(0,color=grey,ls="--",lw=.8);a.set_xlim(-.004,.045);a.set_xticks([0,.01,.02,.03,.04],["0",".01",".02",".03",".04"]);a.set_ylim(4.6,-.6)
a.set_yticks(y,["Persistence","Scalar memory","Three speed bins","Single coefficient","Direct regression"],fontsize=8.25)
a.set_xlabel("Partial Spearman correlation",fontsize=8.5);frame(a,"x");title(a,"A","Traction and forecast error")
a.legend([Line2D([],[],color=teal,marker="o",lw=1.,ms=5),Line2D([],[],color=ochre,marker="D",ls="",ms=4.8)],
         ["Source islands","Bera tissue"],loc="upper left",bbox_to_anchor=(-.02,-.30),ncol=2,borderaxespad=0,handlelength=1.2,handletextpad=.35,columnspacing=1.2,fontsize=8.25)
base=sc.loc[sc.world=="zero","mean_paired_gain_pct"].item()
pert=sc.loc[sc.world!="zero","mean_paired_gain_pct"].sort_values().to_numpy()
assert len(pert)==8
b.scatter([0],[-base],color=navy,marker="D",s=27)
jitter=[0,-.08,.08,-.08,.08,-.1,.1,0]
b.scatter(1+np.array(jitter),-pert,color=ochre,s=18)
b.axhline(0,color=grey,ls="--",lw=.8);b.set_xlim(-.43,1.43);b.set_ylim(-.07,1.14);b.set_yticks([0,.25,.5,.75,1])
b.set_xticks([0,1],["Nominal","Perturbed"],fontsize=8.25)
b.set_ylabel("Increase in RMSE (%)",fontsize=8.5);frame(b);title(b,"B","Adding mechanics")
labels=["Nominal","0.20 px, draw 1","0.20 px, draw 2"]
for row,(_,r) in enumerate(sens.iterrows()):
    v=r["mean"]
    c.errorbar(v,row,xerr=[[v-r.lower],[r.upper-v]],fmt="o",ms=5.,capsize=2.5,color=navy if row==0 else ochre,lw=1.15,zorder=3)
    ci.text(.02,row,f"{v:.4f}  [{r.lower:.4f}, {r.upper:.4f}]".replace("-", "−"),ha="left",va="center",fontsize=8.6)
c.set_xlim(-.0065,.045);c.set_xticks([0,.01,.02,.03,.04],["0",".01",".02",".03",".04"])
c.set_ylim(2.5,-.5);c.set_yticks(range(3),labels)
c.set_xlabel("Partial Spearman correlation",fontsize=8.5)
c.axvline(0,color=grey,ls="--",lw=.8);frame(c,"x")
title(c,"C","Reconstruction sensitivity")
ci.set_ylim(2.5,-.5);ci.set_xlim(0,1);ci.axis("off")
ci.set_title("Mean [95% interval]",loc="left",pad=10,fontsize=9.2)
save(fig,4,"Traction, forecast error and reconstruction sensitivity.",
     "A. Partial Spearman correlations between prior traction magnitude and subsequent velocity error magnitude, adjusted for prior speed, persistence error and radial position. Frame correlations were summarized by the median for each recording. Circles show the mean across 22 islands. Diamonds show one Bera tissue. B. Relative increase in velocity root mean squared error (RMSE) when mechanical predictors were added to the kinematic model. The diamond shows the nominal reconstruction. Each circle is the mean paired change across the 22 islands for one of eight joint perturbation scenarios. C. Correlations for the three-bin forecast after reconstructing traction with aligned component axes. For each draw we perturbed the measured bead displacements using spatially correlated position errors in the loaded and reference frames (standard deviation 0.20 pixels per component). The measured velocities and forecast errors were held fixed. Panel A uses the original traction maps. Error bars in A and C are conditional 95% bootstrap intervals over the 22 islands.",[traction_rel,scenarios_rel,sensitivity_rel])
(output/"captions.json").write_text(json.dumps(captions,ensure_ascii=False,indent=2)+"\n")
(output/"source_hashes.json").write_text(json.dumps(sources,indent=2)+"\n")
values = {
    "fig1": {"step": "Six native intervals at the free edge of expanding MDCK monolayers",
             "edge_endpoint_RMSE_px": edge[keys].to_dict(),
             "dcis_endpoint_RMSE_px": dcis[["source_proposal","validation_chosen_continuous","validation_chosen_selector"]].to_dict("index")},
    "fig2": {"island_count": 22,"paired_velocity_gain_pct": contr.to_dict("records"),
             "functional": functional.to_dict()},
    "fig3": {"source_condition_rows": transfer[models+["n","total_records","oracle_gain_retained_pct","corrected_direction_gain_pct","scalar_direction_gain_pct"]].to_dict("index")},
    "fig4": {"partial_spearman_by_recording_cohort":tr.reset_index()[["dataset","model","mean"]].to_dict("records"),
             "mechanical_RMSE_increase_pct":{"baseline":-base,"perturbed_range":[float(-pert.max()),float(-pert.min())]},"reconstructed_traction":sens[["mean","lower","upper"]].to_dict("index")}
}
(output/"figure_values.json").write_text(json.dumps(values,ensure_ascii=False,indent=2)+"\n")
