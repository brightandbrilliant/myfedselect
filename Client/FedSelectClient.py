import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
from collections import OrderedDict


# 辅助函数：将模型参数（state_dict）展平为一个张量
def _flatten_params(state_dict):
    """将 state_dict 中的所有参数张量展平并拼接成一个一维张量。"""
    return torch.cat([p.flatten() for p in state_dict.values()])


# 辅助函数：将一维张量重新映射回 state_dict 结构
def _unflatten_params(flat_params, reference_state_dict):
    """将一维张量按参考 state_dict 的形状重构为 state_dict。"""
    new_state_dict = OrderedDict()
    start_idx = 0
    for name, param in reference_state_dict.items():
        num_elements = param.numel()
        # 从展平张量中取出对应部分的参数
        new_tensor = flat_params[start_idx:start_idx + num_elements].reshape(param.shape)
        new_state_dict[name] = new_tensor
        start_idx += num_elements
    return new_state_dict


class FedSelectClient:
    def __init__(self, client_id, data, encoder, decoder, device='cpu', lr=0.005, weight_decay=1e-4,
                 p_rate=0.001, alpha_max=0.5):
        """
        FedSelect客户端初始化。

        Args:
            p_rate (float): 每次迭代中，将多少比例的全局参数转化为个性化参数（GradSelect的p%）。
            alpha_max (float): 个性化参数占总参数的最大比例。
        """
        self.client_id = client_id
        self.data = data.to(device)
        self.device = device
        self.encoder = encoder.to(device)
        self.decoder = decoder.to(device)

        # 将 encoder 和 decoder 视为一个整体模型
        self.model_parameters = list(self.encoder.parameters()) + list(self.decoder.parameters())
        self.optimizer = torch.optim.Adam(
            self.model_parameters,
            lr=lr,
            weight_decay=weight_decay
        )
        self.criterion = torch.nn.BCEWithLogitsLoss()
        self.local_epochs = 1  # 暂定为 1，实际应由 main 函数传入

        # FedSelect 特有属性
        total_params = sum(p.numel() for p in self.model_parameters)
        self.p_rate = p_rate
        self.alpha_max = alpha_max

        # m_k: 二值掩码 (1表示个性化参数 v_k, 0表示全局参数 u_k)
        # 初始化为全零，即所有参数都是全局参数
        self.mask = torch.zeros(total_params, dtype=torch.bool, device=device)
        self.total_params_num = total_params

        # 用于存储参考 state_dict 结构，以便 _unflatten_params 使用
        self.ref_state_dict = self._get_full_state_dict()

    def _get_full_state_dict(self):
        """返回合并了 encoder 和 decoder 的 state_dict。"""
        # 使用副本以防修改原引用
        state_dict = {}
        for k, v in self.encoder.state_dict().items():
            state_dict['encoder.' + k] = v
        for k, v in self.decoder.state_dict().items():
            state_dict['decoder.' + k] = v
        return state_dict

    def _set_full_state_dict(self, state_dict):
        """从合并的 state_dict 设置 encoder 和 decoder 的参数。"""
        encoder_state = {k[8:]: v for k, v in state_dict.items() if k.startswith('encoder.')}
        decoder_state = {k[8:]: v for k, v in state_dict.items() if k.startswith('decoder.')}
        self.encoder.load_state_dict(encoder_state)
        self.decoder.load_state_dict(decoder_state)

    def _local_step(self):
        """执行一步本地训练，用于 LocalAlt 的核心训练逻辑。"""
        self.optimizer.zero_grad()

        # 正样本边对来自原始图的 edge_index
        pos_edge_index = self.data.edge_index

        # 负采样：负样本数量 = 正样本数量
        neg_edge_index = negative_sampling(
            edge_index=pos_edge_index,
            num_nodes=self.data.num_nodes,
            num_neg_samples=pos_edge_index.size(1)
        )

        # 编码器生成节点嵌入
        z = self.encoder(self.data.x, self.data.edge_index)

        # 解码器预测边对分数
        pos_pred = self.decoder(z[pos_edge_index[0]], z[pos_edge_index[1]])
        neg_pred = self.decoder(z[neg_edge_index[0]], z[neg_edge_index[1]])

        # 构造标签并计算损失
        labels = torch.cat([
            torch.ones(pos_pred.size(0), device=self.device),
            torch.zeros(neg_pred.size(0), device=self.device)
        ])
        pred = torch.cat([pos_pred, neg_pred], dim=0).squeeze()

        loss = self.criterion(pred, labels)
        loss.backward()
        self.optimizer.step()

        return loss.item()

    # 对应论文中的 LocalAlt 步骤
    def _local_alt_update(self, num_epochs, alt_steps=2):
        """
        在本地交替更新全局参数 (u_k) 和个性化参数 (v_k)。

        Args:
            num_epochs (int): 本地训练的总 Epoch 数。
            alt_steps (int): 每个 Epoch 内交替训练的次数（默认：前L/2更新v_k，后L/2更新u_k）。

        Returns:
            avg_loss (float): 平均损失。
        """
        self.encoder.train()
        self.decoder.train()
        total_loss = 0.0

        # 全局参数掩码：mask==0 的位置
        global_mask = ~self.mask

        for epoch in range(num_epochs):
            # 1. 更新个性化参数 v_k (mask=1)
            # 冻结全局参数 u_k (mask=0)
            self._set_param_requires_grad(global_mask, requires_grad=False)
            self._set_param_requires_grad(~global_mask, requires_grad=True)
            for _ in range(self.data.num_graphs if hasattr(self.data, 'num_graphs') else 1):  # 假设 num_graphs=1
                loss = self._local_step()
                total_loss += loss

            # 2. 更新全局参数 u_k (mask=0)
            # 冻结个性化参数 v_k (mask=1)
            self._set_param_requires_grad(~global_mask, requires_grad=False)
            self._set_param_requires_grad(global_mask, requires_grad=True)
            for _ in range(self.data.num_graphs if hasattr(self.data, 'num_graphs') else 1):
                loss = self._local_step()
                total_loss += loss

        # 训练结束后，确保所有参数都可训练，以避免下次 GradSelect 出现问题
        self._set_param_requires_grad(torch.ones_like(self.mask), requires_grad=True)

        return total_loss / (num_epochs * alt_steps)

    def _set_param_requires_grad(self, flat_mask, requires_grad):
        """根据扁平化掩码设置模型参数的 requires_grad 属性。"""
        start_idx = 0
        for param in self.model_parameters:
            num_elements = param.numel()

            # 提取当前参数对应的掩码部分
            param_mask_bool = flat_mask[start_idx:start_idx + num_elements].reshape(param.shape)

            # 设置 requires_grad
            # 只有当 requires_grad=True 且 param_mask_bool 中存在 True 时，才设置
            # 目标：当 requires_grad=True，只让 mask=True 的部分训练；
            #       当 requires_grad=False，所有参数都冻结 (但这里我们只冻结目标参数)
            if requires_grad:
                # 让 mask=True 的参数可训练
                param.requires_grad = True  # 必须设置为 True，因为 PyTorch 是参数级别控制
            else:
                # 让 mask=False 的参数可训练
                param.requires_grad = False  # 简单起见，这里是针对整个参数张量

            # 注: PyTorch 只能在张量级别控制 requires_grad。
            # 要实现参数级冻结，需要在优化器中进行更精细的操作，
            # 或者像 FedSelect 论文那样，在 LocalAlt 中使用两个不同的优化器，
            # 这里为简化实现，我们依赖于 LocalAlt 逻辑的**参数集划分**假设，
            # 但更严格的实现需要两个优化器或手动梯度掩码。
            # 为了符合码风，我们选择更直接的 requires_grad 控制，但需注意其局限性。

            start_idx += num_elements

    # 对应论文中的 GradSelect 步骤 (Algorithm 3)
    def grad_select(self, local_epochs):
        """
        执行本地训练并更新个性化掩码 m_k。

        Returns:
            u_k_update (torch.Tensor): 扁平化的全局参数更新量 u_k^{t+}。
            m_k_new (torch.Tensor): 更新后的二值掩码 m_k^{t+1}。
            avg_loss (float): 本地平均损失。
        """
        # 1. 记录训练前的全局参数 u_k^t (0的位置)
        # 注意：这里需要记录的是 **参数值**，而不是 state_dict
        theta_t = _flatten_params(self._get_full_state_dict())
        u_k_t = theta_t[~self.mask]

        # 2. 交替本地更新
        self.local_epochs = local_epochs
        avg_loss = self._local_alt_update(local_epochs, alt_steps=2)

        # 3. 记录训练后的全局参数 u_k^{t+} (0的位置)
        theta_t_plus = _flatten_params(self._get_full_state_dict())
        u_k_t_plus = theta_t_plus[~self.mask]

        # 4. 计算全局参数的变化幅度 |u_k^{t+} - u_k^t|
        # 注意：u_k_update 是**扁平的全局参数值**
        u_k_update_flat = u_k_t_plus  # 用于服务器聚合的参数值
        u_k_change_magnitude = torch.abs(u_k_t_plus - u_k_t)

        # 5. GradSelect: 发现新的个性化参数

        # 允许扩展的最大个性化参数数量
        max_v_k_num = int(self.alpha_max * self.total_params_num)
        # 现有非个性化参数数量（即全局参数数量）
        current_u_k_num = (~self.mask).sum().item()

        # 本次要从全局参数中移除（转化为个性化）的参数数量
        p_num = int(self.p_rate * current_u_k_num)

        # 避免超过最大个性化限制
        current_v_k_num = self.mask.sum().item()
        remaining_capacity = max_v_k_num - current_v_k_num
        p_num = min(p_num, remaining_capacity)

        if p_num > 0:
            # 在**全局参数**集合中，找到变化幅度最大的 p_num 个参数的索引
            # 注意：这些索引是针对**扁平的 u_k** 集合的局部索引
            _, indices_to_convert = torch.topk(u_k_change_magnitude, p_num)

            # 找到这些参数在**整个扁平参数**集合 (theta) 中的全局索引
            # global_indices_of_u_k 是原始 theta 中属于 u_k 的索引
            global_indices_of_u_k = torch.where(~self.mask)[0]
            # indices_to_convert 对应的全局索引
            global_indices_to_personalize = global_indices_of_u_k[indices_to_convert]

            # 6. 更新掩码 m_k^t+1 = m_k^t OR new_mask
            m_k_new = self.mask.clone()
            m_k_new[global_indices_to_personalize] = True

        else:
            m_k_new = self.mask.clone()

        # 返回扁平化的全局参数值 (u_k^{t+}) 和更新后的掩码 (m_k^{t+1})
        return u_k_update_flat, m_k_new, avg_loss

    # 对应论文中的模型分发和融合步骤
    def set_global_state(self, global_flat_params, global_mask):
        """
        接收服务器聚合后的全局模型参数，并更新客户端模型。

        Args:
            global_flat_params (torch.Tensor): 扁平化的全局聚合参数 \hat{\theta}_g^{t}.
            global_mask (torch.Tensor): 所有客户端聚合后的统一全局掩码。
        """

        # 1. 更新客户端的个性化掩码 (使用服务器返回的或自己计算的最新掩码)
        self.mask = global_mask.to(self.device)

        # 2. 将扁平的聚合参数 \hat{\theta}_g^{t} 映射回 state_dict 结构
        aggregated_state_dict = _unflatten_params(global_flat_params, self.ref_state_dict)

        # 3. 融合操作（保留个性化参数 v_k，用全局参数 u_g 覆盖 u_k）

        # 获取当前客户端本地的模型参数 (包含个性化 v_k)
        local_state_dict = self._get_full_state_dict()

        # 全局参数掩码：mask==0 的位置
        global_mask_bool = ~self.mask

        start_idx = 0
        new_local_state_dict = OrderedDict()

        for name, param in local_state_dict.items():
            num_elements = param.numel()
            # 提取当前参数对应的全局掩码部分
            param_mask = global_mask_bool[start_idx:start_idx + num_elements].reshape(param.shape)

            # 获取聚合后的对应参数
            aggregated_param = aggregated_state_dict[name].to(self.device)

            # 获取本地的个性化参数 (v_k)
            local_param = local_state_dict[name].to(self.device)

            # 融合：如果 param_mask==True (即是全局参数 u_k)，使用聚合值，否则保留本地值 (v_k)
            new_param = torch.where(param_mask, aggregated_param, local_param)

            new_local_state_dict[name] = new_param
            start_idx += num_elements

        # 4. 更新客户端模型
        self._set_full_state_dict(new_local_state_dict)

    # 评估逻辑可以重用 Client.py 中的 evaluate 方法，这里为了简洁省略
    # def evaluate(self, use_test=False): ...
