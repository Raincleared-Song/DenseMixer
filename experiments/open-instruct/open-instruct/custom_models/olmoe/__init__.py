import os
import torch
from tqdm import tqdm
from safetensors.torch import load_file
from collections import OrderedDict
from .modeling_olmoe import OlmoeForCausalLM, OlmoeModel, OlmoeConfig


def load_olmoe_state_dict(model: OlmoeForCausalLM, path: str):
    '''
    This will load the checkpoint from path, and replace the
    model's parameters with the loaded state dict.
    '''
    print(f"Loading model parameters from: {path}")
    assert os.path.isdir(path), f"{path} is not a directory"
    files = os.listdir(path)
    pt_files = [f for f in files if f.endswith(".pt")]
    if len(pt_files) > 0:
        assert len(pt_files) == 1, f"Expected 1 pt file, but got {len(pt_files)}"
        path = os.path.join(path, pt_files[0])
        state_dict = torch.load(path)
    else:
        sf_files = [f for f in files if f.endswith(".safetensors")]
        state_dict = OrderedDict()
        for sf_file in tqdm(sf_files, desc="Loading safetensors"):
            sf_path = os.path.join(path, sf_file)
            sf_state_dict = load_file(sf_path)
            state_dict.update(sf_state_dict)

    if model.config.moe_mixer_topk is not None and model.config.moe_mixer_topk > 0:
        new_state_dict = OrderedDict()
        for key, val in state_dict.items():
            tokens = key.split(".")
            if all(key not in tokens for key in ["experts", "gate_proj", "up_proj", "down_proj"]):
                new_state_dict[key] = val
            else:
                assert "gate_proj" in tokens or "up_proj" in tokens or "down_proj" in tokens, f"Unexpected key: {key}"
        for lid in range(model.config.num_hidden_layers):
            expert_gate, expert_up, expert_down = [], [], []
            for eid in range(model.config.moe_num_experts):
                expert_gate.append(state_dict[f"model.layers.{lid}.mlp.experts.{eid}.gate_proj.weight"])
                expert_up.append(state_dict[f"model.layers.{lid}.mlp.experts.{eid}.up_proj.weight"])
                expert_down.append(state_dict[f"model.layers.{lid}.mlp.experts.{eid}.down_proj.weight"])
            expert_gate = torch.stack(expert_gate)
            expert_up = torch.stack(expert_up)
            expert_down = torch.stack(expert_down)
            new_state_dict[f"model.layers.{lid}.mlp.gate_proj"] = expert_gate
            new_state_dict[f"model.layers.{lid}.mlp.up_proj"] = expert_up
            new_state_dict[f"model.layers.{lid}.mlp.down_proj"] = expert_down
        del state_dict
        state_dict = new_state_dict

    if model.config.moe_use_fmoe:
        new_state_dict = OrderedDict()
        for key, val in state_dict.items():
            tokens = key.split(".")
            if all(key not in tokens for key in ["experts", "gate_proj", "up_proj", "down_proj"]):
                new_state_dict[key] = val
            else:
                assert "gate_proj" in tokens or "up_proj" in tokens or "down_proj" in tokens, f"Unexpected key: {key}"
        for lid in range(model.config.num_hidden_layers):
            expert_gate, expert_up, expert_down = [], [], []
            for eid in range(model.config.moe_num_experts):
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

    if torch.distributed.get_rank() == 0:
        for key, val in state_dict.items():
            tokens = key.split(".")
            if "layers.0." in key or "layers.5." in key or all(not token.isdigit() for token in tokens):
                print(key, val.shape)
    model.load_state_dict(state_dict, strict=True)
