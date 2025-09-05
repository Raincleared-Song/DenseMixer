# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""OLMoE model configuration"""

import json
from transformers import PretrainedConfig
from transformers.modeling_rope_utils import rope_config_validation
from transformers.modeling_flash_attention_utils import is_flash_attn_available


class OlmoeConfig(PretrainedConfig):
    model_type = "olmoe"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=50304,
        hidden_size=2048,
        intermediate_size=2048,
        num_hidden_layers=16,
        num_attention_heads=16,
        num_key_value_heads=None,
        hidden_act="silu",
        max_position_embeddings=4096,
        initializer_range=0.02,
        rms_norm_eps=1e-05,
        use_cache=True,
        pad_token_id=1,
        bos_token_id=None,
        eos_token_id=50279,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        clip_qkv=None,
        moe_use_fmoe=False,
        moe_router_type="vanilla",
        moe_router_topk=8,
        moe_num_experts=64,
        moe_mixer_topk=-1,
        output_router_logits=False,
        moe_aux_loss_coeff=0.01,
        norm_topk_prob=False,
        use_mup=False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.clip_qkv = clip_qkv
        self.moe_use_fmoe = moe_use_fmoe
        self.moe_router_type = moe_router_type
        self.moe_router_topk = moe_router_topk
        self.moe_num_experts = moe_num_experts
        self.moe_mixer_topk = moe_mixer_topk
        self.output_router_logits = output_router_logits
        self.moe_aux_loss_coeff = moe_aux_loss_coeff
        self.norm_topk_prob = norm_topk_prob
        # Validate the correctness of rotary position embeddings parameters
        # BC: if there is a 'type' field, move it to 'rope_type'.
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        rope_config_validation(self)

        if is_flash_attn_available():
            self._attn_implementation = "flash_attention_2"
            kwargs["_attn_implementation"] = "flash_attention_2"

        self.use_mup = use_mup
        if self.use_mup:
            raise NotImplementedError("MUP is not implemented for OLMoE")

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @classmethod
    def from_json_string(cls, json_string: str):
        return cls(**json.loads(json_string))


__all__ = ["OlmoeConfig"]
