import os
import yaml

def load_cfg(path=None):
    if path is None:
        path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config.yaml"))
    with open(path, "r") as f:
        return yaml.safe_load(f)

