# flow/envs/multiagent/its_two_branch_model.py

import torch
import torch.nn as nn

from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2


class ITSTwoBranchModel(TorchModelV2, nn.Module):
    def __init__(self,
                 obs_space,
                 action_space,
                 num_outputs,
                 model_config,
                 name):
        # 标准签名，千万不要额外加 base_len 这种参数
        TorchModelV2.__init__(self, obs_space, action_space,
                              num_outputs, model_config, name)
        nn.Module.__init__(self)

        # 从 custom_model_config 里读 base_len
        custom_cfg = model_config.get("custom_model_config", {})
        # 默认 15，对 tl 来说是正确的；cav 我们后面会禁止用这个模型
        self.base_len = int(custom_cfg.get("base_len", 15))

        obs_size = int(obs_space.shape[0])

        # 保护性检查：必须 obs_size > base_len
        assert obs_size > self.base_len, \
            f"obs_size={obs_size} <= base_len={self.base_len}"

        # 计算预测特征长度
        self.pred_len = obs_size - self.base_len

        # === 两分支结构 ===
        # base 分支：处理原始 TL 特征（前 base_len 维）
        self.base_branch = nn.Sequential(
            nn.Linear(self.base_len, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        # pred 分支：处理预测特征（后 pred_len 维）
        self.pred_branch = nn.Sequential(
            nn.Linear(self.pred_len, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        # 融合 + 输出
        fused_dim = 64 + 64
        self.fuse = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.logits_layer = nn.Linear(64, num_outputs)
        self.value_layer = nn.Linear(64, 1)
        self._value_out = None

    def forward(self, input_dict, state, seq_lens):
        # obs_flat: [B, obs_dim]
        x = input_dict["obs_flat"].float()
        base = x[..., :self.base_len]          # 前 base_len 维
        pred = x[..., self.base_len:]         # 后 pred_len 维

        h_base = self.base_branch(base)
        h_pred = self.pred_branch(pred)
        h = torch.cat([h_base, h_pred], dim=-1)
        h = self.fuse(h)

        logits = self.logits_layer(h)
        self._value_out = self.value_layer(h).squeeze(-1)
        return logits, state

    def value_function(self):
        return self._value_out


def register_its_two_branch_model():
    # 安全注册：重复调用也不会有问题
    try:
        ModelCatalog.register_custom_model("its_two_branch", ITSTwoBranchModel)
    except Exception:
        pass
