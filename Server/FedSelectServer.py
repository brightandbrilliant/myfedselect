import torch
from collections import OrderedDict


# 辅助函数：计算客户端数量的权重（这里我们使用样本数量作为权重，但 FedSelect 论文通常默认等权重）
# 为了保持 FedSelect 论文的简洁性，我们在这里假设等权重（即 weights=None）
def _calculate_client_weights(client_updates):
    """
    计算客户端的权重。在 FedSelect 中，通常是等权重 (1 / N)。
    如果需要根据数据量加权，client_updates 需要包含数据大小信息。
    这里返回 None 表示等权重。
    """
    return None


class FedSelectServer:
    def __init__(self, global_encoder, global_decoder, device='cpu'):
        """
        FedSelect 服务器初始化。

        Args:
            global_encoder (nn.Module): 全局编码器模型实例。
            global_decoder (nn.Module): 全局解码器模型实例。
            device (torch.device): 设备。
        """
        self.encoder = global_encoder.to(device)
        self.decoder = global_decoder.to(device)
        self.device = device

        # 引用客户端中定义的辅助函数
        # 假设 FedSelectClient.py 中的辅助函数可以被导入
        # from .FedSelectClient import _flatten_params, _unflatten_params 
        # 这里为保持独立性，我们将它们复制到 Server 类中
        self._flatten_params = self._server_flatten_params
        self._unflatten_params = self._server_unflatten_params

        # 用于记录模型的结构和参数总数
        self.ref_state_dict = self._get_full_state_dict()
        self.total_params_num = sum(p.numel() for p in self.ref_state_dict.values())

        # 全局个性化二值掩码（记录在所有客户端中被个性化的参数位置）
        # 初始化为全零，即所有参数都是全局共享的
        self.global_mask = torch.zeros(self.total_params_num, dtype=torch.bool, device=device)

    def _get_full_state_dict(self):
        """返回合并了 encoder 和 decoder 的 state_dict。"""
        state_dict = {}
        for k, v in self.encoder.state_dict().items():
            state_dict['encoder.' + k] = v.cpu()
        for k, v in self.decoder.state_dict().items():
            state_dict['decoder.' + k] = v.cpu()
        return state_dict

    # 辅助函数：将模型参数（state_dict）展平为一个张量 (Server版本)
    def _server_flatten_params(self, state_dict):
        return torch.cat([p.flatten() for p in state_dict.values()])

    # 辅助函数：将一维张量重新映射回 state_dict 结构 (Server版本)
    def _server_unflatten_params(self, flat_params, reference_state_dict):
        new_state_dict = OrderedDict()
        start_idx = 0
        for name, param in reference_state_dict.items():
            num_elements = param.numel()
            new_tensor = flat_params[start_idx:start_idx + num_elements].reshape(param.shape)
            new_state_dict[name] = new_tensor
            start_idx += num_elements
        return new_state_dict

    # 对应论文中的 Global Aggregation 步骤
    def aggregate(self, client_updates):
        """
        执行 FedSelect 异构聚合。

        Args:
            client_updates (list): 包含每个客户端上传信息的列表，每个元素为:
                                   (u_k_update_flat, m_k_new)
                                   - u_k_update_flat (torch.Tensor): 客户端训练后的扁平化全局参数 u_k^{t+}
                                   - m_k_new (torch.Tensor): 客户端更新后的扁平化个性化掩码 m_k^{t+1}

        Returns:
            global_flat_params (torch.Tensor): 聚合后的全局模型参数 \hat{\theta}_g^t
            self.global_mask (torch.Tensor): 更新后的服务器全局个性化掩码
        """
        N = len(client_updates)
        if N == 0:
            return None, self.global_mask

        # 初始化聚合张量和计数张量
        agg_sum = torch.zeros(self.total_params_num, dtype=torch.float32, device=self.device)
        agg_count = torch.zeros(self.total_params_num, dtype=torch.float32, device=self.device)

        # 1. 聚合客户端模型和掩码
        for u_k_update_flat, m_k_new in client_updates:
            # a. 统一更新全局个性化掩码（m_g^t+1 = m_g^t OR m_k^t+1）
            # 只要有一个客户端将其个性化，服务器就认为该位置是全局个性化参数
            self.global_mask = self.global_mask | m_k_new.to(self.device)

            # b. 累加全局参数 (u_k) 和计数
            # global_mask_client: 该客户端的全局参数掩码 (~m_k_new)
            global_mask_client = ~m_k_new.to(self.device)

            # 只在客户端的**全局参数**位置 (mask=0) 进行累加
            agg_sum[global_mask_client] += u_k_update_flat[global_mask_client]
            agg_count[global_mask_client] += 1.0

        # 2. 计算聚合后的全局模型参数 \hat{\theta}_g^t

        # 避免除以零
        agg_count[agg_count == 0] = 1.0  # 如果没有客户端贡献，则该参数不更新 (保持上轮的值)

        # 聚合（加权平均，这里是等权重平均）
        # 仅对 agg_count > 0 的部分进行聚合
        aggregated_global_params = agg_sum / agg_count

        # 3. 构建完整的全局扁平参数 \hat{\theta}_g^t

        # 获取服务器当前模型（上轮或初始化时的模型）的扁平化参数，作为个性化参数的占位符
        theta_g_t = self._flatten_params(self._get_full_state_dict()).to(self.device)

        # 将聚合后的全局参数 (\hat{u}_g^t) 填充回完整的扁平参数张量中
        # 全局参数掩码 (\hat{m}_g^{t+1} == 0 的位置)
        global_param_mask = ~self.global_mask

        # 仅更新全局参数部分
        theta_g_t[global_param_mask] = aggregated_global_params[global_param_mask]

        # 4. 更新服务器全局模型（可选，但推荐）
        new_state_dict = self._unflatten_params(theta_g_t.cpu(), self.ref_state_dict)
        self._set_full_state_dict(new_state_dict)

        # 5. 返回用于分发的全局参数和新的全局掩码
        return theta_g_t, self.global_mask

    def get_global_state(self):
        """
        返回服务器当前模型状态和全局掩码，用于分发给客户端。

        Returns:
            global_flat_params (torch.Tensor): 扁平化的全局模型参数 \hat{\theta}_g^t
            global_mask (torch.Tensor): 全局个性化掩码 m_g^t
        """
        # 返回扁平化参数和掩码
        global_flat_params = self._flatten_params(self._get_full_state_dict()).to(self.device)
        return global_flat_params, self.global_mask

    # 辅助方法：设置服务器模型的 state_dict
    def _set_full_state_dict(self, state_dict):
        encoder_state = {k[8:]: v for k, v in state_dict.items() if k.startswith('encoder.')}
        decoder_state = {k[8:]: v for k, v in state_dict.items() if k.startswith('decoder.')}
        self.encoder.load_state_dict(encoder_state)
        self.decoder.load_state_dict(decoder_state)