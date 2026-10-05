import wandb
api = wandb.Api()
for rid in ["0o0d9tg9", "u4hfjh0i"]:
    r = api.run(f"compvis_thesis/repa-llamagen/{rid}")
    h = r.history(keys=["step"], samples=5)
    print(rid, "_step:", h["_step"].min(), "-", h["_step"].max(),
          "| step:", h["step"].min(), "-", h["step"].max())