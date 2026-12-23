import json

with open("models/gpt2/config.json", "r") as cf:
    config = json.load(cf)

n_head = config["n_head"]
d_model = config["n_embd"]
d_head = d_model // n_head
n_layer = config["n_layer"]
ln_eps = config["layer_norm_epsilon"]
