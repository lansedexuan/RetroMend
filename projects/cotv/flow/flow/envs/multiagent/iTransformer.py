import os
import math
from collections import defaultdict, deque
from typing import Callable, Dict, List, Optional
try:
    # 作为包使用时（例如 flow.envs.multiagent.iTransformer），用相对路径
    from .RevIN import RevIN
except ImportError:
    # 直接 python iTransformer.py 调试时（当前目录跑），退回到顶层导入
    from RevIN import RevIN

import numpy as np
import torch
import torch.nn as nn
import warnings
from gymnasium import spaces
from ray.rllib.env import MultiAgentEnv
from torch.optim.lr_scheduler import ExponentialLR


warnings.filterwarnings("ignore", message=".*CUBLAS_WORKSPACE_CONFIG.*")

# =========================================================
# A. 变量维度位置编码（iTransformer 结构）
# =========================================================
class _PosEncVar(nn.Module):
    """变量/token 维度位置编码（变量为序列、时间为通道）"""
    def __init__(self, d_model: int, max_vars: int = 4096, dropout: float = 0.0):
        super().__init__()
        pe = torch.zeros(max_vars, d_model)
        pos = torch.arange(0, max_vars).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        C = x.size(1)
        return self.drop(x + self.pe[:C].unsqueeze(0))

# =========================================================
# B. iTransformer 主体（支持动态 C）
# =========================================================
class ITransformer(nn.Module):
    """
    纯 iTransformer（不含GNN）：
    输入 X:(B, L, C)  ——[Linear(L->d)]→  Tok:(B, C, d)
                     ——[Var-PosEnc + 可选节点嵌入]→
                     ——[TransformerEncoder(变量维自注意力)]→
                     ——[Linear(d->H)]→        Y:(B, H, C)
    """
    def __init__(self, input_dim, past_len, pred_horizon,
                 d_model=128, n_heads=8, num_layers=4,
                 ff_mult=4, dropout=0.1, max_vars=4096,
                 use_node_embed=True):

        super().__init__()
        self.C = input_dim
        self.L = past_len
        self.H = pred_horizon
        self.d_model = d_model

        # 时间维压缩到 d_model
        self.proj_time = nn.Linear(past_len, d_model)

        self.node_embed = nn.Embedding(input_dim, d_model) if use_node_embed else None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pos = _PosEncVar(d_model, max_vars=max_vars, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_horizon)

        if self.node_embed is not None:
            nn.init.trunc_normal_(self.node_embed.weight, std=0.02)

    # ---------------- 动态 C：允许第一次 forward 自动适配 ----------------
    def forward(self, x):
        B, T, C = x.shape

        if C != self.C:
            if not hasattr(self, "_C_fixed"):
                self._update_C(C, x.device)
                self.C = C
                self._C_fixed = True
                # 不打印，避免刷屏
            else:
                raise RuntimeError(f"[ITS] Inconsistent C: expect {self.C}, got {C}")

        tok = self.proj_time(x.permute(0, 2, 1))

        if self.node_embed is not None:
            idx = torch.arange(C, device=x.device).unsqueeze(0)
            tok = tok + self.node_embed(idx)

        tok = self.pos(tok)
        h = self.encoder(tok)
        h = self.norm(h)
        y = self.head(h).permute(0, 2, 1)
        return y

    # ------------------------------------------------------------------
    def _update_C(self, new_C, device):
        self.C = new_C
        if self.node_embed is not None:
            self.node_embed = nn.Embedding(new_C, self.d_model).to(device)
            nn.init.trunc_normal_(self.node_embed.weight, std=0.02)


# =========================================================
# C. 观测提取器：TL 16维（密度、速度、队列、距离）
# =========================================================
def extract_tl_continuous(
        obs_vec: np.ndarray,
        C: int,
        veh_num_per_edge: dict,
        tl_id: str,
        num_local_edges: int = 4,
        num_observed: int = 1,
        queue_threshold: float = 0.3,
        node_to_edges=None,
    ) -> np.ndarray:
    """
      density_real = 真实车辆数（或你想要的车流密度，不再硬裁剪到 0~1）
      speed_mean   = 真实平均速度（可以是 m/s 或 归一速度，但不 clip）
      queue_len    = 排队车辆比例（0~1，这是变量本身定义）
      dist_mean    = 平均距离或平均距离比例（不 clip）
    """
    v = np.asarray(obs_vec, np.float32).ravel()
    out = np.zeros((C,), np.float32)

    L = num_local_edges
    M = num_observed
    base_len = 3 * L * M + 3
    if v.size < base_len:
        return out

    speeds_raw = v[0:L * M]
    dists_raw  = v[2 * L * M:3 * L * M]

    rl_id_num = int(tl_id.split("center")[1])
    in_edges = node_to_edges[rl_id_num][1][:L]

    lane_feats = []

    for j in range(L):
        edge = in_edges[j]

        # ---- 1) density_real：不再 clip，按你想要的物理含义来 ----
        # 例如 veh_num_per_edge 里已经是“该 edge 上的车辆数”：
        density_real = float(veh_num_per_edge.get(edge, 0.0))

        # ---- 2) 平均速度：不再 clip ----
        sp = float(np.mean(speeds_raw[j * M:(j + 1) * M]))
        # sp 如果是 0~1 的归一速度也没问题，RevIN 会自己处理范围

        # ---- 3) queue_len：这个本身就是比例（0~1），保留即可 ----
        local_d = dists_raw[j * M:(j + 1) * M]
        flags = (local_d < queue_threshold).astype(np.float32)
        queue_len = float(flags.sum())   # 比如看到 3 辆排队就是 3

        # ---- 4) 平均距离：不再 clip ----
        dm = float(np.mean(local_d))
        # 如果 local_d 是“剩余距离占比”，那 dm 还是 0~1；如果是米，dm 就是物理距离

        lane_feats.append((density_real, sp, queue_len, dm))

    # 密度排序逻辑不变
    lane_feats.sort(key=lambda x: x[0], reverse=True)

    idx = 0
    for dens, sp, queue, dist in lane_feats[:C // 4]:
        out[idx:idx + 4] = [dens, sp, queue, dist]
        idx += 4

    return out



def default_extractor(ob: np.ndarray, C: int) -> np.ndarray:
    """兜底：简单截断/补零到 C 维。"""
    ob = np.asarray(ob, dtype=np.float32).ravel()
    if ob.size >= C:
        return ob[:C]
    out = np.zeros((C,), dtype=np.float32)
    out[:ob.size] = ob
    return out


def apply_predictor_ckpt(net, revin, ckpt_state, strict: bool = True):
    """Apply a saved predictor checkpoint to ``net`` and ``revin``.

    P0-2 fix: the old wrapper used ``state.get("model", state)`` +
    ``strict=False``, so every weight was silently skipped because the offline
    trainer saves ``{"net_state": ..., "revin_state": ..., "meta": ...}``.

    Parameters
    ----------
    net : ITransformer
    revin : RevIN | None
        If None, only the network weights are loaded (used before RevIN is
        constructed). If provided, both states must be present.
    ckpt_state : dict
        Either the full checkpoint dict or a raw state_dict.
    strict : bool
        Must stay True for research runs. False is only for debugging.

    Returns
    -------
    dict
        The checkpoint metadata (empty for raw state_dicts).
    """
    if not isinstance(ckpt_state, dict):
        raise TypeError(f"checkpoint must be a dict, got {type(ckpt_state)}")

    if "net_state" in ckpt_state:
        net_state = ckpt_state["net_state"]
    elif "model" in ckpt_state:
        net_state = ckpt_state["model"]
    else:
        net_state = ckpt_state

    meta = ckpt_state.get("meta", {}) or {}
    ckpt_C = meta.get("C")
    if ckpt_C is not None and getattr(net, "C", None) is not None:
        if int(ckpt_C) != int(net.C):
            raise RuntimeError(
                f"checkpoint C={ckpt_C} does not match model C={net.C}; "
                "refusing to load a predictor trained for another scenario."
            )

    net.load_state_dict(net_state, strict=strict)

    if revin is not None:
        if "revin_state" not in ckpt_state:
            raise RuntimeError(
                "checkpoint has no 'revin_state'; cannot load RevIN strictly. "
                "Re-train or re-save with the current trainer."
            )
        revin.load_state_dict(ckpt_state["revin_state"], strict=strict)

    return meta

# =========================================================
# D. Wrapper：拼接预测、在线训练、动态增强 TL 观测
# =========================================================
class ITSPredictorWrapper(MultiAgentEnv):
    """
    功能：
      - 对每个 TL 维护 L 帧真实 16 维特征（密度、速度、排队、距离）
      - 用 iTransformer 做未来 H 帧预测
      - 训练：严格 one-step 对齐，用 hist(t) 预测 real(t+1)
      - 只在拼接到 obs 时对预测加 mask，训练不加 mask
      - 所有打印全部关掉，只有在 ITS_VERBOSE=1 时，logger worker 偶尔打印 MAE
      - 只有一个 logger worker 负责写 loss.log，格式：
            step,loss,MAE,y_true_mean,y_pred_mean
    """

    _printed_once = False  # 全局只控制一次“初始化提示”（现在默认不打印）

    def __init__(
        self,
        env,
        ckpt_path: Optional[str] = None,  # 当前版本不用
        h_used: int = 2,
        device: Optional[str] = None,
        extractor: Callable[[np.ndarray, int, str], np.ndarray] = extract_tl_continuous,
        C_per_agent: Optional[int] = 16,
        worker_idx: int = 0,
    ):
        super().__init__()
        self.env = env

        # === 新增：三个开关 ===
        # ITS_USE_AUG_OBS=0 时，不往 obs 里拼预测特征（步骤1用这个）
        self.use_aug_obs = os.getenv("ITS_USE_AUG_OBS", "1") == "1"
        # ITS_TRAIN_PRED=0 时，不做 online update，只前向预测
        self.train_pred = os.getenv("ITS_TRAIN_PRED", "1") == "1"
        # ITS_USE_SHAPING=0 或 ITS_SHAPING_ALPHA=0 时，不做 reward shaping
        self.use_shaping_flag = os.getenv("ITS_USE_SHAPING", "1") == "1"

        # ---- worker 与日志控制 ----
        self.worker_idx = getattr(env, "worker_index", worker_idx)
        # 约定：worker_idx == 1 的 rollout worker 作为 logger
        self.is_logger = (self.worker_idx == 1)
        # 默认不打印；你要调试时，export ITS_VERBOSE=1
        self.verbose = int(os.getenv("ITS_VERBOSE", "0")) if self.is_logger else 0

        # ---- 设备选择 ----
        dev_env = os.getenv("ITS_DEVICE", "").strip()
        dev_auto = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = (device or dev_env or dev_auto).lower()
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"

        if self.verbose and not ITSPredictorWrapper._printed_once:
            print(f"[ITS] predictor device -> {self.device} (logger={self.is_logger}, worker={self.worker_idx})")
            ITSPredictorWrapper._printed_once = True

        # ---- 历史窗口/预测步数 ----
        self.L = 24
        self.H = 6
        self.h_used = min(h_used, self.H)

        # ---- 用 extractor 推断每个 TL 的特征维度（理论上是 16）----
        # self.extractor = lambda ob, C: default_extractor(ob, C)
        # sample_vec = self.extractor(np.zeros(64, np.float32), C=C_per_agent)
        # C_pa_eff = len(C_per_agent)
        self.extractor = extractor
        C_pa_eff = int(C_per_agent)         # 一般是 16

        # ---- 做一次 env.reset()，确定 TL 数量和原始 obs 维度 ----
        try:
            ret = self.env.reset()
            obs0 = ret[0] if isinstance(ret, tuple) else ret
        except Exception as e:
            raise RuntimeError(f"[ITS] env.reset() failed in ITSPredictorWrapper.__init__: {e}")

        all_keys = sorted(list(obs0.keys()))
        self._aids = self._resolve_tl_ids(obs0)
        if not self._aids:
            self._aids = all_keys
        num_tl = len(self._aids) if len(self._aids) > 0 else 1

        # 每个 TL 的预测特征维度 & 所有 TL 展平后的总维度
        self._C_per_agent = C_pa_eff      # 例如 16
        self.C_total = self._C_per_agent * num_tl

        # 取任意一个 TL 的原始 obs，确定 base_len（一般是 15）
        tl0 = self._aids[0]
        sample_obs = np.asarray(obs0[tl0], dtype=np.float32).ravel()
        self._base_len = int(sample_obs.size)

        if self.verbose:
            print(f"[ITS] Inferred C_total={self.C_total} ({self._C_per_agent}×{num_tl})")

        # ---- iTransformer & 优化器 ----
        self.net = ITransformer(
            input_dim=self.C_total,
            past_len=self.L,
            pred_horizon=self.H,
            d_model=128,
            n_heads=8,
            num_layers=4,
            dropout=0.1
        ).to(self.device)

        # ====== 加载离线预训练 ckpt（P0-2：strict=True，加载 RevIN）======
        # 允许：
        #  1) 构造函数直接传 ckpt_path
        #  2) 或者通过环境变量 ITS_CKPT 传入
        if ckpt_path is None:  # 把 None/"" 都当成“没传”
            ckpt_env = os.getenv("ITS_CKPT", "").strip()
            ckpt_path = ckpt_env or None

        ckpt_state = None
        self._loaded_from_ckpt = False
        if ckpt_path is not None and os.path.isfile(ckpt_path):
            ckpt_state = torch.load(ckpt_path, map_location=self.device)
            self._loaded_from_ckpt = True
            if self.verbose:
                print(f"[ITS] Loaded offline predictor ckpt from: {ckpt_path}")
        else:
            if self.verbose and ckpt_path is not None:
                print(f"[ITS][WARN] ckpt not found: {ckpt_path}, use random init.")

        # RevIN 必须在加载 revin_state 之前创建；同时把它的 affine 参数纳入优化器
        self.revin = RevIN(self.C_total).to(self.device)
        if ckpt_state is not None:
            apply_predictor_ckpt(self.net, self.revin, ckpt_state, strict=True)

        # 冻结 predictor 时必须 eval()，否则 dropout 会让推理结果随机；
        # 在线训练时才 train()。
        if self.train_pred:
            self.net.train()
        else:
            self.net.eval()

        #学习率
        # ------- 固定学习率 + 指数衰减 -------
        # 若加载了离线 ckpt，则默认用更小 lr 做微调；否则用稍大的 lr 从零学
        if self._loaded_from_ckpt:
            default_lr = 1e-5    # 微调用的小学习率
        else:
            default_lr = 3e-5

        self.base_lr = float(os.getenv("ITS_LR", str(default_lr)))

        self.opt = torch.optim.AdamW(
            list(self.net.parameters()) + list(self.revin.parameters()),
            lr=self.base_lr,
            weight_decay=1e-5,
        )

        # 设定一个很简单的指数衰减：
        #  - 训练过程中一共“有效更新” 100000 次时，
        #    学习率从 base_lr 衰减到 base_lr * 0.1
        decay_steps = 100000
        decay_factor = 0.1  # 最终 lr / 初始 lr

        gamma = decay_factor ** (1.0 / decay_steps)  # 每次 opt.step() 后乘上的系数

        self.scheduler = ExponentialLR(self.opt, gamma=gamma)


        # ---- 统一 loss.log：只由 logger worker 创建 / 写入 ----
        scen = getattr(env, "exp_tag", None) or os.getenv("ITS_SCEN", "CoTV")
        proj_root = os.getcwd().split("flow")[0]
        scen_root = os.path.join(proj_root, "output", scen)
        scen_dir = os.path.join(scen_root, "loss_data")
        os.makedirs(scen_dir, exist_ok=True)
        self._loss_log_path = os.path.join(scen_dir, "loss.log")

        if self.is_logger:
            if not os.path.exists(self._loss_log_path):
                with open(self._loss_log_path, "w") as f:
                    f.write("step,loss,MAE,y_true_mean,y_pred_mean\n")
            if self.verbose:
                print(f"[ITS] Logger worker={self.worker_idx} writing to {self._loss_log_path}")

        # ★ 详细日志：按四个变量类型（dens/speed/queue/dist）记录均值和 MAE
        self._loss_detail_log_path = os.path.join(scen_dir, "loss_detail.log")
        if self.is_logger:
            if not os.path.exists(self._loss_detail_log_path):
                with open(self._loss_detail_log_path, "w") as f:
                    f.write(
                        "step,"
                        "dens_true_mean,dens_pred_mean,dens_mae,"
                        "speed_true_mean,speed_pred_mean,speed_mae,"
                        "queue_true_mean,queue_pred_mean,queue_mae,"
                        "dist_true_mean,dist_pred_mean,dist_mae\n"
                    )


        # ---- 历史与 action_space ----
        self._hist: Dict[str, deque] = defaultdict(lambda: deque(maxlen=self.L))
        self._base_act_space = getattr(self.env, "action_space", None)
        self.action_space = self._base_act_space

        # ---- 在构造阶段就把 obs_space 定死：base_len + h_used * C_per_agent ----
        add_len = int(self.h_used * self._C_per_agent)   # ★ 只和单个 TL 有关，不乘 num_tl
        lo = -np.inf * np.ones(self._base_len + add_len, dtype=np.float32)
        hi = np.inf * np.ones(self._base_len + add_len, dtype=np.float32)

        # 前 base_len 沿用 [0,1] 范围（原始 TL obs 已归一化）
        lo[:self._base_len] = 0.0
        hi[:self._base_len] = 1.0

        self._aug_space = spaces.Box(low=lo, high=hi, dtype=np.float32)
        # self.observation_space = self._aug_space

        # ★ 关键：步骤1要保持 RL 看到的空间不变
        if self.use_aug_obs:
            # USE_AUG_OBS=1 时，RL 看到 75 维（27+48）
            self.observation_space = self._aug_space
        else:
            # USE_AUG_OBS=0 时，RL 看到原始 env 的 observation_space（27 维）
            base_obs_space = getattr(self.env, "observation_space", self._aug_space)
            self.observation_space = base_obs_space

        if self.verbose:
            print(f"[ITS][obs_space] TL base={self._base_len}, add={add_len}, final={self._base_len + add_len}")

        # ---- matmul 配置 ----
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        # ---- 输入缓冲 ----
        # IMPORTANT (P0): _x_cpu must *share* memory with _x_np. The old code
        # called .pin_memory(), which copies once at __init__ time (before the
        # buffer is filled) and then never sees later writes -> NaN predictions.
        self._x_np = np.empty((1, self.L, self.C_total), np.float32)
        self._x_cpu = torch.from_numpy(self._x_np)

        # ---- 训练节奏 ----
        self.global_step = 0
        # 若已加载离线 ckpt，则默认不做 warmup（=0）；否则默认 2000 步热身
        if self._loaded_from_ckpt:
            default_warmup = 0
        else:
            default_warmup = 2000
        self.warmup_steps = int(os.getenv("ITS_WARMUP_STEPS", str(default_warmup)))
        self.update_every = int(os.getenv("ITS_UPDATE_EVERY", "2"))
        self.shaping_alpha = float(os.getenv("ITS_SHAPING_ALPHA", "0.02"))

        self._last_pred_for_obs = None
        self._last_train_mae = None

        self._debug_interval = int(os.getenv("ITS_DEBUG_INTERVAL", "600"))
        self._eval_log: List[List[float]] = []
        self._warmup_announced = False

        # 1. 动态获取环境的物理极限
        # 尝试从底层网络获取最大速度，如果获取失败则用默认值 15
        try:
            max_speed = self.env.k.network.max_speed()
        except:
            max_speed = 15.0

        # 尝试获取路网中最长道路的长度
        try:
            # 获取所有边的长度
            edge_lengths = [self.env.k.network.edge_length(e) for e in self.env.k.network.get_edge_list()]
            max_len = max(edge_lengths) if edge_lengths else 300.0
        except:
            max_len = 300.0

        # 2. 计算归一化系数 (1 / max_value)

        # Density (密度):
        # 假设车辆长度+间距约 7.5米 (参考 traffic_light_grid.py 中的 w_nor 计算)
        # 一条路能塞下的最大车数 = max_len / 7.5
        # 所以系数 = 1 / (max_len / 7.5) = 7.5 / max_len
        norm_dens = 7.5 / max_len

        # Speed (速度): 1 / max_speed
        norm_speed = 1.0 / max_speed

        # Queue (排队):
        # 排队通常是密度的一部分，可以用相同的系数，或者稍微放宽
        # 这里为了简单，复用密度的系数（或者是 1/max_len * 7.5）
        norm_queue = 7.5 / max_len

        # Dist (距离): 1 / max_len
        norm_dist = 1.0 / max_len

        # 3. 组装 Mask
        if self.verbose:
            print(f"[ITS] Auto-Norm: max_speed={max_speed:.1f}, max_len={max_len:.1f}")
            print(
                f"[ITS] Mask values: dens={norm_dens:.4f}, speed={norm_speed:.4f}, queue={norm_queue:.4f}, dist={norm_dist:.4f}")

        mask4 = torch.tensor([norm_dens, norm_speed, norm_queue, norm_dist], dtype=torch.float32)

        repeat_times = int(self.C_total // 4)
        self._mask = mask4.repeat(repeat_times).view(1, 1, -1).to(self.device)

        self.last_actions = {}

    # 透传 env 其它属性
    def __getattr__(self, name):
        if name in ("env", "_aug_space", "_base_obs_space", "_base_act_space"):
            raise AttributeError
        return getattr(self.env, name)

    # =========================================================
    #  Logger 写 loss.log 的小工具（保证只有一个线程写）
    # =========================================================
    def _log_loss_line(self, step: int, loss_val: float,
                       mae: float, y_true_mean: float, y_pred_mean: float):
        if not self.is_logger or self._loss_log_path is None:
            return
        try:
            with open(self._loss_log_path, "a") as f:
                f.write(f"{int(step)},{loss_val:.6f},{mae:.6f},{y_true_mean:.6f},{y_pred_mean:.6f}\n")
        except Exception:
            # 文件写失败直接忽略，不打日志
            pass

    def _log_detail_line(self, step: int,
                         true_mean_per_var: torch.Tensor,
                         pred_mean_per_var: torch.Tensor,
                         mae_per_var: torch.Tensor):
        """
        true_mean_per_var / pred_mean_per_var / mae_per_var: shape = [4]
        按 [dens, speed, queue, dist] 顺序写入 loss_detail.log
        """
        if (not self.is_logger) or (self._loss_detail_log_path is None):
            return
        try:
            # 全部统计量都用 float 存在一个列表里
            nums: List[float] = []
            for i in range(4):
                nums.extend([
                    float(true_mean_per_var[i].item()),
                    float(pred_mean_per_var[i].item()),
                    float(mae_per_var[i].item()),
                ])

            # 第一个字段是整数 step，后面都是带 6 位小数的浮点
            line = ",".join(
                [str(int(step))] + [f"{v:.6f}" for v in nums]
            ) + "\n"

            with open(self._loss_detail_log_path, "a") as f:
                f.write(line)
        except Exception:
            pass

    # =========================================================
    #  TL id 与边映射（P0-4：grid / SumoNetwork 兼容；固定车道顺序）
    # =========================================================
    def _resolve_tl_ids(self, obs) -> list:
        """Return TL agent ids present in ``obs`` (grid and Dublin best-effort)."""
        tl_ids = []
        try:
            tl_ids = [
                str(t) for t in self.env.k.traffic_light.get_ids()
                if str(t) in obs
            ]
        except Exception:
            tl_ids = []
        if not tl_ids:
            tl_ids = sorted([str(k) for k in obs if "center" in str(k)])
        if not tl_ids:
            tl_ids = sorted([str(k) for k in obs if "." not in str(k)])
        if not tl_ids:
            tl_ids = sorted([str(k) for k in obs])
        return tl_ids

    def _build_tl_edge_map(self, tl_ids) -> dict:
        """Map each TL to its incoming edges in a fixed network order."""
        mapping = getattr(self.env, "mapping_inc", None)
        if isinstance(mapping, dict):
            raw = mapping
        else:
            nm = getattr(self.env.network, "node_mapping", None)
            if isinstance(nm, dict):
                raw = nm
            elif isinstance(nm, (list, tuple)) and len(nm) > 0 and all(
                isinstance(x, (list, tuple)) and len(x) == 2 for x in nm
            ):
                # TrafficLightGridNetwork.node_mapping -> [("center0", [edges]), ...]
                raw = {k: v for k, v in nm}
            elif isinstance(nm, (list, tuple)) and len(nm) == 4 and isinstance(nm[0], dict):
                # SumoNetwork.node_mapping -> (mapping_inc, num_max, mapping_out, num_out_max)
                raw = nm[0]
            else:
                raise RuntimeError(
                    "Cannot interpret env.network.node_mapping for TL edge mapping; "
                    "expected grid list, SumoNetwork 4-tuple, or dict."
                )

        try:
            edge_set = set(self.env.k.network.get_edge_list())
        except Exception:
            edge_set = set()

        def _normalize_edge(name):
            name = str(name)
            if not edge_set or name in edge_set:
                return name
            # SumoNetwork mapping_inc contains lane ids; strip the lane suffix.
            candidate = name.rsplit("_", 1)[0]
            return candidate if candidate in edge_set else name

        edge_map = {}
        for tl in tl_ids:
            edges = raw.get(tl, raw.get(str(tl), []))
            edge_map[str(tl)] = [_normalize_edge(e) for e in edges]

        if not any(edge_map.values()):
            raise RuntimeError(
                f"TL edge map is empty for tl_ids={tl_ids}; check network.node_mapping."
            )
        return edge_map

    # =========================================================
    #  从 SUMO 获取真实特征（每个 TL）
    # =========================================================
    def _get_real_features(self) -> np.ndarray:
        Cpa = self._C_per_agent          # 每个 TL 的特征维度（例如 16）
        L = int(getattr(self, "_num_local_edges", 0) or 0)
        if L <= 0:
            L = int(getattr(self.env, "num_local_edges", 0) or 4)
        if 4 * L > Cpa:
            raise RuntimeError(
                f"num_local_edges={L} needs C_per_agent >= {4 * L}, got {Cpa}. "
                "Dublin/variable-length intersections need the P2 adapter; "
                "refusing to silently truncate features."
            )
        M = int(getattr(self.env, "num_observed", 1))

        edge_map = getattr(self, "_tl_edge_map", None)
        if not edge_map:
            edge_map = self._build_tl_edge_map(self._aids)
            self._tl_edge_map = edge_map

        out = []
        queue_thresh_m = 10.0

        for aid in self._aids:
            in_edges = edge_map.get(str(aid), [])[:L]
            lane_feats = []

            for edge in in_edges:
                try:
                    vehs = self.env.k.vehicle.get_ids_by_edge(edge)
                except Exception:
                    vehs = []

                try:
                    edge_len = float(self.env.k.network.edge_length(edge))
                except Exception:
                    edge_len = 0.0

                dens = float(len(vehs))

                # Closest to the intersection first (largest position).
                vehs_sorted = sorted(
                    vehs,
                    key=lambda vid: self.env.k.vehicle.get_position(vid),
                    reverse=True,
                )[:M]

                if vehs_sorted:
                    speeds = [
                        self.env.k.vehicle.get_speed(vid)
                        for vid in vehs_sorted
                    ]
                    sp = float(np.mean(speeds))
                else:
                    sp = 0.0

                if vehs_sorted and edge_len > 1e-6:
                    dists = [
                        edge_len - self.env.k.vehicle.get_position(vid)
                        for vid in vehs_sorted
                    ]
                    dist_mean = float(np.mean(dists))
                    flags = (np.asarray(dists) < queue_thresh_m).astype(np.float32)
                    queue_len = float(flags.sum())
                else:
                    dist_mean = edge_len if edge_len > 0 else 0.0
                    queue_len = 0.0

                lane_feats.append((dens, sp, queue_len, dist_mean))

            # Fixed-length padding; do NOT sort by density (token identity must
            # stay aligned with the network order).
            while len(lane_feats) < L:
                lane_feats.append((0.0, 0.0, 0.0, 0.0))

            tl_vec = []
            for (dens, sp, q, dist) in lane_feats:
                tl_vec += [dens, sp, q, dist]

            if len(tl_vec) < Cpa:
                tl_vec += [0.0] * (Cpa - len(tl_vec))
            tl_vec = np.asarray(tl_vec[:Cpa], dtype=np.float32)
            out.append(tl_vec)

        feat = np.concatenate(out, axis=0).astype(np.float32)
        return feat



    # =========================================================
    #  重建 obs_space：原始 TL obs + 预测拼接
    # =========================================================
    def _rebuild_aug_space(self, obs_dict: Dict[str, np.ndarray]):
        # 只根据当前 obs 更新一下 TL agent 列表，不再改空间形状
        self._aids = self._resolve_tl_ids(obs_dict)

        if self.verbose:
            add_len = int(self.h_used * self._C_per_agent)
            print(f"[ITS][obs_space] TL base={self._base_len}, add={add_len}, final={self._base_len + add_len}")


    # =========================================================
    #  reset：初始化历史 + 用 hist(0) 预测下一步，拼到 obs0
    # =========================================================
    def reset(self, *, seed=None, options=None):
        ret = self.env.reset(seed=seed) if seed is not None else self.env.reset()
        raw_obs = ret[0] if isinstance(ret, tuple) else ret

        self._raw_obs = {k: np.asarray(v, np.float32) for k, v in raw_obs.items()}

        # 识别 TL agents，并建立固定的 TL→进口道映射（P0-4）
        self._aids = self._resolve_tl_ids(raw_obs)
        self._tl_edge_map = self._build_tl_edge_map(self._aids)
        self._num_local_edges = int(
            getattr(self.env, "num_local_edges", 0)
            or max(len(v) for v in self._tl_edge_map.values())
        )

        # 重建 obs_space
        self._rebuild_aug_space(raw_obs)

        # 初始化历史：用 reset 后的真实值 real(0)，填满 L 帧
        real0 = self._get_real_features()
        self._hist = defaultdict(lambda: deque(maxlen=self.L))
        Cpa = self._C_per_agent

        for idx, aid in enumerate(self._aids):
            start = idx * Cpa
            end = start + Cpa
            v = real0[start:end]
            for _ in range(self.L):
                self._hist[aid].append(v.copy())

        self._last_pred_for_obs = None
        self._last_train_mae = None
        self._eval_log = []

        # 用 hist(0) 做一次预测 → 只用于 obs0（不训练）
        A = len(self._aids)
        Cpa = self._C_per_agent
        if A > 0:
            for t in range(self.L):
                row = [self._hist[aid][t] for aid in self._aids]
                self._x_np[0, t, :] = np.concatenate(row, axis=0)

            x_tensor = (
                self._x_cpu.to(self.device, non_blocking=True)
                if self.device.startswith("cuda") else self._x_cpu
            )

            with torch.no_grad():
                if self.device.startswith("cuda"):
                    with torch.amp.autocast("cuda"):
                        # ★ 1) 在时间维上用 RevIN 归一化
                        x_norm = self.revin(x_tensor, 'norm')  # (1, L, C_total)
                        # ★ 2) 喂给 iTransformer
                        y_norm = self.net(x_norm)  # (1, H, C_total)
                        # ★ 3) 反归一化回原来的物理尺度
                        yhat = self.revin(y_norm, 'denorm')  # (1, H, C_total)
                else:
                    x_norm = self.revin(x_tensor, 'norm')
                    y_norm = self.net(x_norm)
                    yhat = self.revin(y_norm, 'denorm')


                # 时间平滑
                beta = 0.7
                for t in range(1, yhat.shape[1]):
                    yhat[:, t, :] = beta * yhat[:, t - 1, :] + (1 - beta) * yhat[:, t, :]

                self._last_pred_for_obs = yhat[:, :self.h_used, :].detach()

                y_for_obs = yhat * self._mask
                y_local_all = (
                    y_for_obs[:, :self.h_used, :]
                    .detach().cpu().numpy().reshape(self.h_used, A, Cpa).astype(np.float32)
                )

            if self.use_aug_obs:
                # ★ USE_AUG_OBS=1 时：拼接 base + 预测特征
                obs_aug = {}
                for tl_idx, aid in enumerate(self._aids):
                    base = self._raw_obs[aid]
                    y_local = y_local_all[:, tl_idx, :].reshape(-1)
                    obs_aug[aid] = np.concatenate([base, y_local], axis=0).astype(np.float32)

                for k, v in self._raw_obs.items():
                    if k not in obs_aug:
                        obs_aug[k] = v.astype(np.float32)
            else:
                # ★ USE_AUG_OBS=0 时：直接用原始 obs，不加预测
                obs_aug = {k: v.astype(np.float32) for k, v in self._raw_obs.items()}
        else:
            obs_aug = self._raw_obs

        self.last_actions = {}

        return obs_aug, {k: {} for k in raw_obs.keys()}

    # =========================================================
    #  保存 eval 日志（可选）
    # =========================================================
    def save_predictor_eval(self, path="output/its_eval_metrics.npy"):
        if not self._eval_log:
            if self.verbose:
                print("[ITS][Eval] No prediction log found.")
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, np.array(self._eval_log, dtype=np.float32))
        if self.verbose:
            print(f"[ITS][Eval] Saved predictor metrics -> {path}")

    # =========================================================
    #  step：严格 one-step 对齐
    #   1) 用 hist(t) 预测 real(t+1)
    #   2) env.step 拿 real(t+1)，用来训练
    #   3) 更新 hist → hist(t+1)，再算 next 预测，拼到 obs
    # =========================================================
    def step(self, action_dict):

        Cpa = self._C_per_agent
        A = len(self._aids)

        # -------- (1) 用 hist(t) 做一次前向，准备训练用的预测 --------
        y_pred_train_full = None
        if A > 0:
            for t in range(self.L):
                row = [self._hist[aid][t] for aid in self._aids]
                self._x_np[0, t, :] = np.concatenate(row, axis=0)

            x_tensor = (
                self._x_cpu.to(self.device, non_blocking=True)
                if self.device.startswith("cuda") else self._x_cpu
            )

            if self.device.startswith("cuda"):
                with torch.amp.autocast("cuda"):
                    x_norm = self.revin(x_tensor, 'norm')          # ★
                    y_norm = self.net(x_norm)                      # ★
                    y_pred_train_full = self.revin(y_norm, 'denorm')  # ★ (1, H, C_total)
            else:
                x_norm = self.revin(x_tensor, 'norm')
                y_norm = self.net(x_norm)
                y_pred_train_full = self.revin(y_norm, 'denorm')

            # y_pred_train_full = torch.clamp(y_pred_train_full, 0.0, 1.0)
            #
            # # 时间平滑
            # beta = 0.7
            # for t in range(1, y_pred_train_full.shape[1]):
            #     y_pred_train_full[:, t, :] = \
            #         beta * y_pred_train_full[:, t - 1, :] + \
            #         (1 - beta) * y_pred_train_full[:, t, :]

        # -------- (2) 环境前进一步，拿到 obs(t+1) / real(t+1) --------
        ret = self.env.step(action_dict)
        if len(ret) == 4:
            obs, rewards, dones, infos = ret
            terminateds = dones
            truncateds = {k: False for k in dones}
            terminateds["__all__"] = all(terminateds.values())
        else:
            obs, rewards, terminateds, truncateds, infos = ret

        self._raw_obs = {k: np.asarray(v, np.float32) for k, v in obs.items()}
        real_next = self._get_real_features()  # real(t+1)

        # -------- (3) 用 y_pred_train_full(t→t+1) 拟合 real(t+1) --------
        if (
            self.train_pred
            and (self.global_step >= self.warmup_steps)
            and (y_pred_train_full is not None)
            and (self.global_step % self.update_every == 0)
        ):
            try:
                y_true = torch.from_numpy(real_next).float().to(self.device).unsqueeze(0)
                # ★ 只用第一个 horizon 做 one-step loss
                y_pred = y_pred_train_full[:, 0, :]  # (1, C_total)，已经是 RevIN 反归一化后的预测

                # ---------- 全局 L1 loss ----------
                loss = torch.mean(torch.abs(y_pred - y_true))  # L1

                self.opt.zero_grad(True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                # ★ 每次真正更新参数之后，做一步 lr 衰减
                self.scheduler.step()

                # ---------- 四个变量分开统计 ----------
                # 约定特征顺序: [dens, speed, queue, dist] 按车道重复展开
                yt = y_true.detach().view(-1, 4)   # (num_lanes * num_tl, 4)
                yp = y_pred.detach().view(-1, 4)

                mae_per_var = torch.mean(torch.abs(yp - yt), dim=0)        # [4]
                true_mean_per_var = torch.mean(yt, dim=0)                  # [4]
                pred_mean_per_var = torch.mean(yp, dim=0)                  # [4]

                mae = torch.mean(torch.abs(yp - yt)).item()                # 标量 MAE
                self._last_train_mae = mae

                y_true_mean = float(y_true.mean().item())
                y_pred_mean = float(y_pred.mean().item())
                loss_val = float(loss.item())

                self._eval_log.append([
                    float(self.global_step),
                    loss_val,
                    float(mae),
                    y_true_mean,
                    y_pred_mean,
                ])

                # 只由 logger worker 写 summary loss.log
                self._log_loss_line(
                    step=self.global_step,
                    loss_val=loss_val,
                    mae=mae,
                    y_true_mean=y_true_mean,
                    y_pred_mean=y_pred_mean,
                )

                # ★ 写详细 loss_detail.log（按四个变量）
                self._log_detail_line(
                    step=self.global_step,
                    true_mean_per_var=true_mean_per_var,
                    pred_mean_per_var=pred_mean_per_var,
                    mae_per_var=mae_per_var,
                )

                # ★ 打印（可选）：包含四个变量的真实均值、预测均值、MAE
                if self.verbose and (self.global_step % self._debug_interval == 0):
                    d_t, s_t, q_t, dist_t = [x.item() for x in true_mean_per_var]
                    d_p, s_p, q_p, dist_p = [x.item() for x in pred_mean_per_var]
                    d_m, s_m, q_m, dist_m = [x.item() for x in mae_per_var]

                    cur_lr = self.scheduler.get_last_lr()[0]

                    print(
                        f"[ITS][Train] step={self.global_step} lr={cur_lr:.6e} "
                        f"MAE_all={mae:.4f} "
                        f"  [dens_mae={d_m:.4f}, speed_mae={s_m:.4f}, "
                        f"queue_mae={q_m:.4f}, dist_mae={dist_m:.4f}]"
                    )
                    print(
                        f"true_mean=[dens={d_t:.3f}, speed={s_t:.3f}, "
                        f"queue={q_t:.3f}, dist={dist_t:.3f}], "
                        f"  pred_mean=[dens={d_p:.3f}, speed={s_p:.3f}, "
                        f"queue={q_p:.3f}, dist={dist_p:.3f}]"
                    )

            except Exception:
                # online update 失败不打印，避免刷屏
                pass

        else:
            # 只打印一次状态提示；冻结时不要误报“开始在线训练”。
            if not self.train_pred:
                if self.verbose and (not self._warmup_announced):
                    print(f"[ITS] predictor frozen (ITS_TRAIN_PRED=0), step={self.global_step}.")
                    self._warmup_announced = True
            elif self.verbose and (not self._warmup_announced) and (self.global_step >= self.warmup_steps):
                print(f"[ITS] warmup finished at step={self.global_step}, start online training.")
                self._warmup_announced = True

        # -------- (4) 更新历史到 t+1 --------
        for idx, aid in enumerate(self._aids):
            start = idx * Cpa
            end = start + Cpa
            self._hist[aid].append(real_next[start:end])

        # -------- (5) 用 hist(t+1) 再做一次前向，得到用于 obs(t+1) 的预测 --------
        if A > 0:
            for t in range(self.L):
                row = [self._hist[aid][t] for aid in self._aids]
                self._x_np[0, t, :] = np.concatenate(row, axis=0)

            x_tensor2 = (
                self._x_cpu.to(self.device, non_blocking=True)
                if self.device.startswith("cuda") else self._x_cpu
            )

            with torch.no_grad():
                if self.device.startswith("cuda"):
                    with torch.amp.autocast("cuda"):
                        x_norm2 = self.revin(x_tensor2, 'norm')  # ★
                        y_norm2 = self.net(x_norm2)  # ★
                        yhat_next = self.revin(y_norm2, 'denorm')  # ★
                else:
                    x_norm2 = self.revin(x_tensor2, 'norm')
                    y_norm2 = self.net(x_norm2)
                    yhat_next = self.revin(y_norm2, 'denorm')

                beta = 0.7
                for t in range(1, yhat_next.shape[1]):
                    yhat_next[:, t, :] = \
                        beta * yhat_next[:, t - 1, :] + \
                        (1 - beta) * yhat_next[:, t, :]

                # 记录“未 mask 的预测”
                self._last_pred_for_obs = yhat_next[:, :self.h_used, :].detach()

                # 只在 obs 上加 mask
                y_for_obs = yhat_next * self._mask
                y_for_obs = torch.clamp(y_for_obs, -1.0, 2.0)
                # --- 新增调试打印 ---
                if self.verbose and self.global_step % 100 == 0:
                    # 打印一下 obs 的最大/最小值，确认是否在 0-1 之间
                    print(
                        f"[ITS][Debug] Obs Stats: min={y_for_obs.min().item():.3f}, max={y_for_obs.max().item():.3f}, mean={y_for_obs.mean().item():.3f}")
                # ------------------
                y_local_all = (
                    y_for_obs[:, :self.h_used, :]
                    .detach().cpu().numpy().reshape(self.h_used, A, Cpa).astype(np.float32)
                )

            if self.use_aug_obs:
                # ★ USE_AUG_OBS=1：拼接 base + 预测特征
                obs_aug = {}
                for tl_idx, aid in enumerate(self._aids):
                    base = self._raw_obs[aid]
                    y_local = y_local_all[:, tl_idx, :].reshape(-1)
                    obs_aug[aid] = np.concatenate([base, y_local], axis=0).astype(np.float32)

                for k, v in self._raw_obs.items():
                    if k not in obs_aug:
                        obs_aug[k] = v.astype(np.float32)
            else:
                # ★ USE_AUG_OBS=0：只返回原始 obs
                obs_aug = {k: v.astype(np.float32) for k, v in self._raw_obs.items()}
        else:
            obs_aug = self._raw_obs

        # -------- (6) 把最新训练误差写进 infos，方便 ROI 分析 --------
        try:
            if "__common__" not in infos:
                infos["__common__"] = {}
            if self._last_train_mae is not None:
                infos["__common__"]["pred_mae"] = float(self._last_train_mae)
        except Exception:
            pass

        # -------- (7) 用“预测队列增加量”做一个小的 reward shaping（可选）--------
        try:
            # ★ 步骤1：ITS_USE_SHAPING=0 或 ITS_SHAPING_ALPHA=0 时，直接跳过
            if (not self.use_shaping_flag) or (self.shaping_alpha == 0.0):
                pass
            else:
                Cpa = self._C_per_agent
                A = len(self._aids)
                if A > 0 and self._last_pred_for_obs is not None:
                    # (1, h_used, C_total) -> (h_used, C_total)
                    y_future = self._last_pred_for_obs.detach().cpu().numpy()[0]
                    h_used = self.h_used
                    alpha = self.shaping_alpha  # 使用 __init__ 里配置的 shaping 系数

                    for tl_idx, aid in enumerate(self._aids):
                        if aid not in rewards:
                            continue

                        # ---- 0) 保存原始压力奖励，后面好算比例 ----
                        base_r = float(rewards[aid])

                        start = tl_idx * Cpa
                        end = start + Cpa

                        # 1) 当前真实队列（用 real_next 对应的 t+1 状态）
                        current_vec = real_next[start:end]           # shape: (Cpa,)
                        current_block = current_vec.reshape(-1, 4)   # (lanes, 4)
                        queue_now = float(current_block[:, 2].mean())

                        # 2) 未来若干步预测队列（时间加权平均）
                        block = y_future[:h_used, start:end].reshape(h_used, -1, 4)

                        # [获取预测数据]
                        # block shape: (h_used, lanes, 4)
                        # index 0 = Density, index 1 = Speed
                        block = y_future[:h_used, start:end].reshape(h_used, -1, 4)

                        # ... (获取 block 代码不变) ...

                        # 1. 纯净的密度计算
                        dens_by_t = block[:, :, 0].mean(axis=1)
                        weights = np.linspace(1.0, 0.5, h_used, dtype=np.float32)
                        weights = weights / weights.sum()
                        dens_future = float((dens_by_t * weights).sum())

                        # 2. 密度惩罚：使用 __init__ 读取的 shaping_alpha（P0-8）
                        alpha = float(self.shaping_alpha)
                        shape_r = float(alpha * dens_future)

                        # 3. 最终 Reward
                        rewards[aid] = base_r - shape_r

                        # [日志打印回滚]
                        if (
                                self.is_logger
                                and self.verbose
                                and (self.global_step % self._debug_interval == 0)
                        ):
                            # 防止分母为0
                            den = max(abs(base_r), 0.05)
                            ratio = shape_r / den
                            print(
                                f"[ITS][Shape] step={self.global_step} aid={aid} "
                                f"base={base_r:.4f}, "
                                f"shape={-shape_r:.4f}, "
                                f"ratio={ratio:.3f}"
                            )
        except Exception:
            # shaping 失败就静默跳过，避免训练崩
            pass

        self.global_step += 1
        return obs_aug, rewards, terminateds, truncateds, infos
