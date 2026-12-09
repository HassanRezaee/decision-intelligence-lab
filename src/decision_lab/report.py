"""Generate the report entirely from recorded evaluation outputs."""
from pathlib import Path
import json
import html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS={"historical":"Historical mean","last_week":"Last week","ridge_point":"Ridge / point","boosting_point":"Boosting / point","ridge_quantile":"Ridge / quantile","ridge_stochastic":"Ridge / stochastic","ridge_cvar":"Ridge / CVaR","oracle":"Oracle"}
MODELS={"last_week":"Last week","trailing_mean":"Historical mean","ridge":"Ridge","boosting":"Boosting"}
COLORS={"historical":"#84909a","last_week":"#b49a6c","ridge_point":"#426b92","boosting_point":"#9a6987","ridge_quantile":"#c18449","ridge_stochastic":"#177e80","ridge_cvar":"#587944","oracle":"#333d46"}


def plot_report(out):
    out=Path(out)
    w=pd.read_csv(out/"weekly.csv"); a=pd.read_csv(out/"allocations.csv")
    f=pd.read_csv(out/"forecast_metrics.csv"); s=pd.read_csv(out/"summary.csv")
    meta=json.loads((out/"metadata.json").read_text())
    base=s[np.isclose(s.capacity_factor,1.)].copy(); actual=w[np.isclose(w.capacity_factor,1.)].copy()
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","figure.facecolor":"white","axes.facecolor":"white","axes.grid":True,"grid.alpha":.2,"axes.axisbelow":True,"savefig.dpi":160})
    def save(fig,name):
        fig.tight_layout(pad=1.5); fig.savefig(out/f"{name}.png",bbox_inches="tight"); plt.close(fig)
    # All values here come from backtest results, not illustrative data.
    order=base.sort_values("mean_regret",ascending=True)
    fig,ax=plt.subplots(figsize=(9,4.5)); y=np.arange(len(order))
    ax.barh(y,order.mean_regret,color=[COLORS[p] for p in order.policy]); ax.set_yticks(y,[LABELS[p] for p in order.policy]); ax.invert_yaxis()
    for i,v in enumerate(order.mean_regret): ax.text(v+max(order.mean_regret)*.015,i,f"{v:.1f}",va="center",fontsize=9)
    ax.set_xlim(0,max(order.mean_regret)*1.16);ax.set_xlabel("Mean excess cost above perfect-information allocation (cost units/week)");ax.set_title(f"Decision regret · {meta['test_weeks']} held-out weeks, nominal capacity",loc="left");save(fig,"decision_regret")
    fig,ax=plt.subplots(figsize=(8.6,4.9))
    for policy in ["historical","ridge_point","boosting_point","ridge_stochastic","ridge_cvar","oracle"]:
        g=s[s.policy==policy].sort_values("capacity_factor")
        ax.plot(g.mean_booking_cost,100*g.service,marker="o",label=LABELS[policy],color=COLORS[policy],ls="--" if policy=="oracle" else "-")
    ax.set_xlabel("Mean booked-capacity cost (synthetic units/week)");ax.set_ylabel("Observed-demand coverage (%)");ax.set_title("Capacity and service trade-off",loc="left");ax.legend(ncol=2,fontsize=8,loc="lower right");save(fig,"cost_service")
    # Representative, predetermined first test week. No cherry-picking by regret.
    week=meta["first_test_week"]; g=a[(a.week==week)&np.isclose(a.capacity_factor,1.)]
    fig,axs=plt.subplots(2,1,figsize=(10,5.6),sharex=True)
    for k,segment in enumerate(["casual","registered"]):
        ax=axs[k]; names=[x for x in g[g.policy=="ridge_point"].slot.unique() if x.endswith(segment)]; ix=np.arange(len(names)); width=.2
        actual_v=g[g.policy=="oracle"].set_index("slot").loc[names,"actual"]
        ax.bar(ix-.3,actual_v,width,label="Observed rentals",color="#adb7bd")
        for j,p in enumerate(["ridge_point","ridge_stochastic","oracle"]):
            v=g[g.policy==p].set_index("slot").loc[names,"allocated"]
            ax.bar(ix+(-.1+j*.2),v,width,label=LABELS[p],color=COLORS[p])
        ax.set_ylabel(f"{segment.title()}\n100-rental units");ax.set_xticks(ix,[n.split('-')[0] for n in names])
    axs[0].legend(ncol=4,fontsize=8,loc="upper left");fig.suptitle(f"First scored week · {week} · demand and allocated capacity",fontweight="bold",x=.08,ha="left");save(fig,"weekly_allocation")
    fig,ax=plt.subplots(figsize=(9,4.5))
    for p in ["historical","ridge_point","boosting_point","ridge_stochastic","ridge_cvar"]:
        g=actual[actual.policy==p].sort_values("week"); ax.plot(pd.to_datetime(g.week),g.regret.cumsum(),label=LABELS[p],color=COLORS[p])
    ax.set_ylabel("Cumulative decision regret (cost units)");ax.set_title("Regret accumulated across the chronological test period",loc="left");ax.legend(ncol=2,fontsize=8);fig.autofmt_xdate();save(fig,"cumulative_regret")
    fig,ax=plt.subplots(figsize=(8,4.5)); mapping={"last_week":"last_week","trailing_mean":"historical","ridge":"ridge_point","boosting":"boosting_point"}
    for _,r in f.iterrows():
        p=mapping[r.model]; rr=base[base.policy==p].iloc[0]; ax.scatter(r.mae,rr.mean_regret,s=85,color=COLORS[p]);ax.annotate(MODELS[r.model],(r.mae,rr.mean_regret),xytext=(6,7),textcoords="offset points",fontsize=9)
    ax.margins(x=.18,y=.2);ax.set_xlabel("Forecast MAE (100-rental units per cell)");ax.set_ylabel("Mean decision regret (cost units/week)");ax.set_title("Prediction quality versus decision quality",loc="left");save(fig,"forecast_vs_decision")
    fig,ax=plt.subplots(figsize=(9,4.5)); names=["historical","last_week","ridge_point","boosting_point","ridge_quantile","ridge_stochastic","ridge_cvar"]
    m=base.set_index("policy").loc[names]; ix=np.arange(len(names));ax.bar(ix-.18,100*m.casual_service,.36,label="Casual",color="#b88753");ax.bar(ix+.18,100*m.registered_service,.36,label="Registered",color="#267f84");ax.set_xticks(ix,[LABELS[p] for p in names],rotation=24,ha="right");ax.set_ylabel("Demand coverage (%)");ax.set_ylim(0,105);ax.set_title("Asymmetric shortage penalties create different segment outcomes",loc="left");ax.legend();save(fig,"segment_service")
    figures=[("decision_regret","Lower is better. Oracle is a retrospective bound, not a deployable policy."),("cost_service","Each curve uses weekly capacity factors 0.8, 1.0 and 1.2; the horizontal axis measures booking cost only, not total loss."),("weekly_allocation","First test week, selected in advance. Each allocated block represents 100 rental-equivalent units."),("cumulative_regret","All scored weeks appear in chronological order."),("forecast_vs_decision","Only comparable point forecasts and their deterministic allocation policies are shown."),("segment_service","Shortage penalties differ by segment by design; coverage is volume-weighted.")]
    cols=["policy","mean_cost","mean_regret","tail_cost","service","mean_booking_cost","median_solver_ms","time_limit_count"]
    table=base[cols].copy();table.policy=table.policy.map(LABELS);table.service*=100;table=table.rename(columns={"service":"service (%)"})
    boot=pd.DataFrame.from_dict(meta["paired_cost_delta_vs_ridge_point"],orient="index");boot.index=[LABELS.get(p,p) for p in boot.index]
    doc=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Decision Intelligence Lab | Reference backtest</title><style>body{{font:16px/1.6 system-ui,sans-serif;color:#25343b;background:#fff;max-width:1120px;margin:40px auto;padding:0 24px}}h1,h2{{line-height:1.2}}h1{{font-size:34px}}.note{{border-left:3px solid #177e80;padding:0 16px;color:#445760}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:7px;text-align:right;border-bottom:1px solid #dfe5e7}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf2f3}}figure{{margin:30px 0}}img{{max-width:100%;height:auto}}figcaption{{font-size:14px;color:#52636b}}.scroll{{overflow:auto}}a{{color:#176f74}}</style></head><body><h1>Decision Intelligence Lab</h1><p>Rolling-origin demand forecasts and capacity allocation · reference run</p><p class="note">Real Capital Bikeshare daily rental observations; simulated capacities and costs. No claim about actual operator savings or unmet demand. {meta['test_weeks']} weeks ({meta['first_test_week']} to {meta['last_test_week']} week starts), {meta['policy_evaluations']} policy evaluations.</p><h2>Nominal capacity results</h2><div class="scroll">{table.to_html(index=False,float_format=lambda x:f'{x:.2f}',border=0)}</div><h2>Paired weekly cost differences vs ridge point</h2><div class="scroll">{boot.to_html(float_format=lambda x:f'{x:.2f}',border=0)}</div><p>Negative differences favor the named policy. Circular moving-block intervals are descriptive: only {meta['test_weeks']} weeks are scored.</p>'''
    import base64
    for name,caption in figures:
        encoded=base64.b64encode((out/f'{name}.png').read_bytes()).decode()
        doc+=f'<figure><img alt="{html.escape(name.replace("_"," "))}" src="data:image/png;base64,{encoded}"><figcaption>{html.escape(caption)}</figcaption></figure>'
    doc+=f'<h2>Reproducibility</h2><pre>{html.escape(json.dumps(meta,indent=2))}</pre><p>Raw predictions, scenario provenance, allocation decisions and solver statuses are shipped in the same report directory. Data attribution: <a href="https://doi.org/10.24432/C5W894">Fanaee-T (2013), UCI Bike Sharing</a>, CC BY 4.0.</p></body></html>'
    (out/"report.html").write_text(doc,encoding="utf-8")
