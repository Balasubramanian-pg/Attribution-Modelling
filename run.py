import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulate import simulate, to_touch_table, to_panel, CHANNELS, TRUE_BETA
import models as M

sim = simulate()
touches = to_touch_table(sim)
X, dec, y = to_panel(sim)
print(f"HCPs={len(sim['cw'])} conversions={(sim['cw']>=0).sum()} touches={len(touches)}")

res = {k: M.rule_based(touches, k) for k in ["first", "last", "linear", "time_decay"]}
res["markov"] = M.markov(touches)
res["shapley"] = M.shapley(touches)
res["logit_hazard"], coefs = M.logit_incremental(X, dec, y)
res["TRUTH"] = sim["truth"]

counts = pd.DataFrame(res)
share = counts / counts.sum() * 100
mae = share.drop(columns="TRUTH").sub(share["TRUTH"], axis=0).abs().mean().sort_values()
counts.round(1).to_csv("results_counts.csv"); share.round(1).to_csv("results_share_pct.csv")
print("\nShare of attributed conversions (%)\n", share.round(1))
print("\nMAE vs true incremental share (pp)\n", mae.round(2))
print("\nlogit coefs vs true beta\n", pd.DataFrame({"est": coefs, "true": TRUE_BETA}).round(2))

ax = share.plot.bar(figsize=(12, 5), width=0.85)
ax.set_ylabel("% of attributed conversions"); ax.set_title("Attribution by method vs simulated ground truth")
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig("attribution_comparison.png", dpi=130)
