import glob
import json

import pandas as pd

rows = []
for path in sorted(glob.glob("results/resnet18_*.json")):
    d = json.load(open(path))
    c, v, t = d["config"], d["val"], d["test"]
    pc = t["per_class"]
    rows.append(dict(
        loss=c.get("loss", "ce"), sampler=c.get("sampler", "none"), seed=c["seed"],
        val_f1=v["macro_f1"], test_f1=t["macro_f1"], test_bal=t["balanced_accuracy"],
        test_auc=t["macro_roc_auc"],
        mac_P=pc["Macrophage"]["precision"], mac_R=pc["Macrophage"]["recall"],
        neu_P=pc["Neutrophil"]["precision"], neu_R=pc["Neutrophil"]["recall"],
        train_min=d["train_seconds"] / 60))

df = pd.DataFrame(rows)
print("Every run:")
print(df.round(3).to_string(index=False))

g = df.drop(columns="seed").groupby(["loss", "sampler"]).agg(["mean", "std"]).round(3)
g[("runs", "")] = df.groupby(["loss", "sampler"]).size()
print("\nBy strategy (mean and std across seeds):")
print(g.to_string())