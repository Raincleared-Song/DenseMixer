import os
import json
import torch
import shutil
import argparse
from collections import OrderedDict
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    args = parser.parse_args()

    model_path = args.model_path
    shutil.copy(f"custom_models/olmoe/modeling_olmoe.py", f"{model_path}/modeling_olmoe.py")
    shutil.copy(f"custom_models/olmoe/configuration_olmoe.py", f"{model_path}/configuration_olmoe.py")

    if not os.path.exists(f"{model_path}/config.json.bak"):
        config_path = f"{model_path}/config.json"
        with open(config_path, "r") as f:
            config = json.load(f)
        shutil.copy(config_path, f"{model_path}/config.json.bak")

        config["architectures"] = ["OlmoeForCausalLM"]
        # all checkpoints converted to FastMoE format
        config["moe_router_type"] = "vanilla"
        config["moe_use_fmoe"] = True
        config["moe_mixer_topk"] = -1
        config["moe_aux_loss_coeff"] = 0
        config["auto_map"] = {
            "AutoConfig": "configuration_olmoe.OlmoeConfig",
            "AutoModel": "modeling_olmoe.OlmoeModel",
            "AutoModelForCausalLM": "modeling_olmoe.OlmoeForCausalLM",
            "AutoModelForSeq2SeqLM": "modeling_olmoe.OlmoeForCausalLM",
            "AutoModelForSequenceClassification": "modeling_olmoe.OlmoeForCausalLM"
        }
        with open(config_path, "w") as f:
            json.dump(config, f, indent=4)

    config_path = f"{model_path}/config.json.bak"
    with open(config_path, "r") as f:
        config = json.load(f)

    if not os.path.exists(f"{model_path}/pytorch_model.bin.index.json.bak"):
        assert os.path.exists(f"{model_path}/pytorch_model.bin.index.json")
        shutil.move(f"{model_path}/pytorch_model.bin.index.json", f"{model_path}/pytorch_model.bin.index.json.bak")

    index_path = f"{model_path}/pytorch_model.bin.index.json.bak"
    with open(index_path, "r") as f:
        weight_map = json.load(f)["weight_map"]
    all_weight_files = sorted(list(set(weight_map.values())))
    all_weight_files = [f"{model_path}/{file}" for file in all_weight_files]

    state_dict = OrderedDict()
    for file in all_weight_files:
        if os.path.exists(file):
            shutil.move(file, file + ".bak")
        file = file + ".bak"
        state_dict.update(torch.load(file, map_location="cpu"))

    moe_mixer_topk = config.get("moe_mixer_topk", -1)
    moe_use_fmoe = config.get("moe_use_fmoe", False)
    if moe_mixer_topk > 0:
        new_state_dict = OrderedDict()
        for key, val in state_dict.items():
            tokens = key.split(".")
            if all(key not in tokens for key in ["experts", "gate_proj", "up_proj", "down_proj"]):
                new_state_dict[key] = val
            else:
                assert "gate_proj" in tokens or "up_proj" in tokens or "down_proj" in tokens, f"Unexpected key: {key}"
        for lid in range(config["num_hidden_layers"]):
            new_state_dict[f"model.layers.{lid}.mlp.experts.gate_proj.weight"] = state_dict[f"model.layers.{lid}.mlp.gate_proj"]
            new_state_dict[f"model.layers.{lid}.mlp.experts.up_proj.weight"] = state_dict[f"model.layers.{lid}.mlp.up_proj"]
            new_state_dict[f"model.layers.{lid}.mlp.experts.down_proj.weight"] = state_dict[f"model.layers.{lid}.mlp.down_proj"]
        del state_dict
        state_dict = new_state_dict

    elif not moe_use_fmoe:
        new_state_dict = OrderedDict()
        for key, val in state_dict.items():
            tokens = key.split(".")
            if all(key not in tokens for key in ["experts", "gate_proj", "up_proj", "down_proj"]):
                new_state_dict[key] = val
            else:
                assert "gate_proj" in tokens or "up_proj" in tokens or "down_proj" in tokens, f"Unexpected key: {key}"
        for lid in range(config["num_hidden_layers"]):
            expert_gate, expert_up, expert_down = [], [], []
            for eid in range(config["moe_num_experts"]):
                expert_gate.append(state_dict[f"model.layers.{lid}.mlp.experts.{eid}.gate_proj.weight"])
                expert_up.append(state_dict[f"model.layers.{lid}.mlp.experts.{eid}.up_proj.weight"])
                expert_down.append(state_dict[f"model.layers.{lid}.mlp.experts.{eid}.down_proj.weight"])
            expert_gate = torch.stack(expert_gate)
            expert_up = torch.stack(expert_up)
            expert_down = torch.stack(expert_down)
            new_state_dict[f"model.layers.{lid}.mlp.experts.gate_proj.weight"] = expert_gate
            new_state_dict[f"model.layers.{lid}.mlp.experts.up_proj.weight"] = expert_up
            new_state_dict[f"model.layers.{lid}.mlp.experts.down_proj.weight"] = expert_down
        del state_dict
        state_dict = new_state_dict

    torch.save(state_dict, f"{model_path}/pytorch_model.bin")
    print(f"Converted model to HF format and saved to {model_path}")

    test_hf_model(model_path)


def test_hf_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    assert tokenizer.apply_chat_template is not None
    AutoConfig.from_pretrained(model_path)
    AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True)
    print("Test passed")


if __name__ == "__main__":
    main()
