import os
import pandas as pd
import wandb

ENTITY = "compvis_thesis"
PROJECT = "repa-llamagen"
OUTDIR = "wandb_export"

CONFIGS = {
    "baseline":      ["e4ux4ffq"],
    "diag_l2.0":     ["0pss5jy5", "kpo0whj3"],
    "diag_l4.0":     ["fj67eqd1"],
    "prefix_l0.5":   ["n27qf402", "ma2drv5d"],
    "prefix_l2.0":   ["x4677pvh"],
    "prefix_l2.0_s1": ["0o0d9tg9", "u4hfjh0i"],
    "full_l0.5":     ["iz1dncv5", "n7dq1z2f"],
    "full_l2.0":     ["stabzirc"],
    "full_l4.0":     ["4bxn7e5h", "7zl869rb"],
}

STEP_COL = "step"
KEYS = ["step", "loss/lm", "loss/align", "loss/total", "fid_1000"]

def fetch_run(api, run_id):
    run = api.run(f"{ENTITY}/{PROJECT}/{run_id}")
    rows = list(run.scan_history(keys=None, page_size=10000))
    df = pd.DataFrame(rows)
    keep = [k for k in KEYS if k in df.columns]
    missing = [k for k in KEYS if k not in df.columns]
    if missing:
        print(f"    warning: {run_id} missing {missing}")
    return df[keep]


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    api = wandb.Api()

    for name, run_ids in CONFIGS.items():
        print(f"{name}:")
        parts = []
        for rid in run_ids:
            print(f"  fetching {rid}")
            parts.append(fetch_run(api, rid))

        df = pd.concat(parts, ignore_index=True)

        df = df.sort_values(STEP_COL)
        df = df.drop_duplicates(subset=STEP_COL, keep="last")
        df = df.reset_index(drop=True)

        path = os.path.join(OUTDIR, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"  -> {path}  ({len(df)} rows, "
              f"steps {df[STEP_COL].min():.0f}-{df[STEP_COL].max():.0f})")


if __name__ == "__main__":
    main()