import sys
import torch

p = sys.argv[1]
d = torch.load(p, map_location="cpu", weights_only=True)
print("checkpoint :", p)
print("epoch      :", d.get("epoch"))
print("best_acc   :", d.get("best_acc"))
cfg = d.get("config", {})
print("target_epochs:", cfg.get("epochs"), "| mixup:", cfg.get("mixup_alpha"),
      "| lr:", cfg.get("lr"), "| label_smoothing:", cfg.get("label_smoothing"))
vm = d.get("val_metrics")
if vm:
    print("last val   : loss=%.4f acc=%.2f%%" % (vm["loss"], vm["accuracy"] * 100))
