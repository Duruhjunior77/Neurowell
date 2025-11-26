import yaml, os

def load_cfg(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def makedirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)
