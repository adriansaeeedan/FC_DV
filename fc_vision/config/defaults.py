"""Default configuration schema for fc-vision.

The default config is a plain dict (compatible with OmegaConf DictConfig).
Every experiment YAML is merged on top of these defaults, so omitted keys
automatically get sensible values.
"""

from __future__ import annotations

DEFAULTS: dict = {
    # ------------------------------------------------------------------ task
    "task": {
        "type": None,  # required: Detection | Classification | ...
    },
    # ----------------------------------------------------------------- model
    "model": {
        "type": None,  # required
    },
    # ---------------------------------------------------------------- dataset
    "dataset": {
        "type": None,  # required
        "train": {},
        "val": {},
        "transforms": [],
    },
    # ------------------------------------------------------------------ loss
    "loss": {
        "type": None,  # required
    },
    # --------------------------------------------------------------- optimizer
    "optimizer": {
        "type": "Adam",
        "lr": 1e-3,
        "weight_decay": 1e-4,
    },
    # --------------------------------------------------------------- scheduler
    "scheduler": {
        "type": "StepLR",
        "step_size": 10,
        "gamma": 0.1,
    },
    # --------------------------------------------------------------- training
    "training": {
        "epochs": 12,
        "batch_size": 16,
        "num_workers": 4,
        "checkpoint_interval": 1,   # save every N epochs
        "log_interval": 50,         # log every N steps
        "grad_clip": None,          # float or null
        "mixed_precision": False,
        "device": "cuda",
        "output_dir": "output",
        "seed": 42,
    },
    # ------------------------------------------------------------- evaluation
    "evaluation": {
        "type": None,       # inferred from task if null
        "metrics": [],      # task-specific defaults used when empty
    },
}
