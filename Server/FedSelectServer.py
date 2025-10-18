import torch
from collections import OrderedDict
import torch.nn as nn


# 辅助函数：将模型参数（state_dict）展平为一个张量 (Server版本)
def _server_flatten_params(state_dict):
    return torch.cat([p.cpu().flatten() for p in state_dict.values()])


# 辅助函数：将一维张量重新映射回 state_dict 结构 (Server版本)
def _server_unflatten_params(flat_params, reference_state_dict):
    new_state_dict = OrderedDict()
    start_idx = 0
    for name, param in reference_state_dict.items():
        num_elements = param.numel()
        new_tensor = flat_params[start_idx:start_idx + num_elements].reshape(param.shape).clone()
        new_state_dict[name] = new_tensor
        start_idx += num_elements
    return new_state_dict


class FedSelectServer:
    def __init__(self, global_encoder, global_decoder, device='cpu'):

        self.encoder = global_encoder.to(device)
        self.decoder = global_decoder.to(device)
        self.device = device

        self._flatten_params = _server_flatten_params
        self._unflatten_params = _server_unflatten_params

        self.ref_state_dict = self._get_full_state_dict(cpu=True)
        self.total_params_num = sum(p.numel() for p in self.ref_state_dict.values())

        # 全局个性化二值掩码 m_g (在 CPU)
        self.global_mask = torch.zeros(self.total_params_num, dtype=torch.bool, device='cpu')

    def _get_full_state_dict(self, cpu=False):
        """返回合并了 encoder 和 decoder 的 state_dict。"""
        state_dict = {}
        target_device = 'cpu' if cpu else self.device

        for k, v in self.encoder.state_dict().items():
            state_dict['encoder.' + k] = v.to(target_device)
        for k, v in self.decoder.state_dict().items():
            state_dict['decoder.' + k] = v.to(target_device)
        return state_dict

    def _set_full_state_dict(self, state_dict):
        """从合并的 state_dict 设置 encoder 和 decoder 的参数。"""
        encoder_state = {k[8:]: v.to(self.device) for k, v in state_dict.items() if k.startswith('encoder.')}
        decoder_state = {k[8:]: v.to(self.device) for k, v in state_dict.items() if k.startswith('decoder.')}
        self.encoder.load_state_dict(encoder_state)
        self.decoder.load_state_dict(decoder_state)

    # 对应论文中的 Global Aggregation 步骤
    def aggregate(self, client_updates):
        """
        执行 FedSelect 异构聚合。

        Args:
            client_updates (list): 包含 (FULL TENSOR, FULL MASK) 的列表。
        """
        N = len(client_updates)
        if N == 0:
            return self._flatten_params(self._get_full_state_dict(cpu=True)), self.global_mask

        # 初始化聚合张量和计数张量 (在 CPU)
        agg_sum = torch.zeros(self.total_params_num, dtype=torch.float32, device='cpu')
        agg_count = torch.zeros(self.total_params_num, dtype=torch.float32, device='cpu')

        # 1. 聚合客户端模型和掩码
        for u_k_update_flat, m_k_new in client_updates:

            # a. 统一更新全局个性化掩码 m_g^t+1 = m_g^t OR m_k^t+1
            self.global_mask = self.global_mask | m_k_new.cpu()

            # b. 识别客户端的全局参数位置 (mask=0)
            global_mask_client = ~m_k_new.cpu()  # FULL MASK

            # c. **核心修复：** 从上传的 FULL 张量中，使用 FULL MASK 提取 PARTIAL 全局参数 (u_k^{t+})
            # u_k_partial: PARTIAL TENSOR (用于聚合)
            u_k_partial = u_k_update_flat[global_mask_client]

            # d. 找到服务器 FULL AGGREGATION TENSOR 中对应于全局参数的位置索引
            full_indices_of_u_k = torch.where(global_mask_client)[0]

            # 检查尺寸是否匹配： PARTIAL 张量 vs. PARTIAL 索引数量 (现在应该总是匹配)
            if u_k_partial.size(0) != full_indices_of_u_k.size(0):
                # 如果这个错误出现，说明掩码和上传的张量结构存在根本性不一致。
                print(
                    f"FATAL ERROR: Sliced param count ({u_k_partial.size(0)}) does not match expected index count ({full_indices_of_u_k.size(0)}). Skipping client.")
                continue

            # e. 累加：使用 PARTIAL 张量更新 FULL AGGREGATION TENSOR 中对应的 PARTIAL 位置
            agg_sum[full_indices_of_u_k] += u_k_partial
            agg_count[full_indices_of_u_k] += 1.0

        # 2. 计算聚合后的全局模型参数 \hat{\theta}_g^t

        theta_g_t = self._flatten_params(self._get_full_state_dict(cpu=True))

        aggregated_mask = agg_count > 0

        # 聚合（加权平均，这里是等权重平均）
        aggregated_global_params = agg_sum[aggregated_mask] / agg_count[aggregated_mask]

        # 将聚合后的全局参数 (\hat{u}_g^t) 填充回完整的扁平参数张量中
        theta_g_t[aggregated_mask] = aggregated_global_params

        # 3. 更新服务器全局模型
        new_state_dict = self._unflatten_params(theta_g_t, self.ref_state_dict)
        self._set_full_state_dict(new_state_dict)

        # 4. 返回用于分发的全局参数和新的全局掩码
        return theta_g_t, self.global_mask
