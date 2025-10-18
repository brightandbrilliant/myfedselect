import torch
import torch.nn as nn
from collections import OrderedDict
from torch_geometric.utils import negative_sampling
import torch.nn.functional as F


# 辅助函数：将模型参数（state_dict）展平为一个张量
def _flatten_params(state_dict):
    """将 state_dict 中的所有参数张量展平并拼接成一个一维张量。"""
    return torch.cat([p.cpu().flatten() for p in state_dict.values()])


# 辅助函数：将一维张量重新映射回 state_dict 结构
def _unflatten_params(flat_params, reference_state_dict):
    """将一维张量按参考 state_dict 的形状重构为 state_dict。"""
    new_state_dict = OrderedDict()
    start_idx = 0
    for name, param in reference_state_dict.items():
        num_elements = param.numel()
        new_tensor = flat_params[start_idx:start_idx + num_elements].reshape(param.shape).clone()
        new_state_dict[name] = new_tensor
        start_idx += num_elements
    return new_state_dict


class FedSelectClient:
    def __init__(self, client_id, data, encoder, decoder, device='cpu', lr=0.005, weight_decay=1e-4,
                 p_rate=0.001, alpha_max=0.5):

        self.client_id = client_id
        self.data = data
        self.device = device
        self.encoder = encoder.to(device)
        self.decoder = decoder.to(device)

        self.model_parameters = list(self.encoder.parameters()) + list(self.decoder.parameters())

        # 保持所有参数 requires_grad=True，依赖梯度掩码实现解耦
        for p in self.model_parameters:
            p.requires_grad = True

        self.optimizer = torch.optim.Adam(
            self.model_parameters,
            lr=lr,
            weight_decay=weight_decay
        )
        self.criterion = torch.nn.BCEWithLogitsLoss()

        total_params = sum(p.numel() for p in self.model_parameters)
        self.p_rate = p_rate
        self.alpha_max = alpha_max
        self.mask = torch.zeros(total_params, dtype=torch.bool, device='cpu')
        self.total_params_num = total_params
        self.ref_state_dict = self._get_full_state_dict(cpu=True)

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

    def _local_forward_backward(self):
        """执行一步本地训练的前向和后向传播。"""
        data_on_device = self.data.to(self.device)

        self.optimizer.zero_grad()

        pos_edge_index = data_on_device.edge_index

        neg_edge_index = negative_sampling(
            edge_index=pos_edge_index,
            num_nodes=data_on_device.num_nodes,
            num_neg_samples=pos_edge_index.size(1)
        )

        z = self.encoder(data_on_device.x, data_on_device.edge_index)

        pos_pred = self.decoder(z[pos_edge_index[0]], z[pos_edge_index[1]])
        neg_pred = self.decoder(z[neg_edge_index[0]], z[neg_edge_index[1]])

        labels = torch.cat([
            torch.ones(pos_pred.size(0), device=self.device),
            torch.zeros(neg_pred.size(0), device=self.device)
        ])
        pred = torch.cat([pos_pred, neg_pred], dim=0).squeeze()

        loss = self.criterion(pred, labels)
        loss.backward()

        return loss.item()

    def _apply_grad_mask(self, is_global_update):
        """
        零出不应被更新的参数的梯度。
        - is_global_update=True: 归零 v_k 梯度（mask=1）。
        - is_global_update=False: 归零 u_k 梯度（mask=0）。
        """
        mask_on_device = self.mask.to(self.device)

        # zero_mask: 1 表示要被归零的部分
        zero_mask = mask_on_device if is_global_update else ~mask_on_device

        start_idx = 0
        for param in self.model_parameters:
            num_elements = param.numel()

            if param.grad is not None:
                param_zero_mask = zero_mask[start_idx:start_idx + num_elements].reshape(param.shape)

                # 应用掩码: 只有当 param_zero_mask=True 时，梯度才被设置为 0.0
                param.grad.data[param_zero_mask] = 0.0

            start_idx += num_elements

    # 对应论文中的 LocalAlt 步骤
    def _local_alt_update(self, num_epochs):
        """在本地交替更新全局参数 (u_k) 和个性化参数 (v_k)。"""
        self.encoder.train()
        self.decoder.train()
        total_loss = 0.0

        half_epochs = max(1, num_epochs // 2)

        # 1. 更新个性化参数 v_k (mask=1)
        for _ in range(half_epochs):
            loss = self._local_forward_backward()
            total_loss += loss

            # 梯度掩码: 归零全局参数 (u_k) 的梯度
            self._apply_grad_mask(is_global_update=False)
            self.optimizer.step()

            # 2. 更新全局参数 u_k (mask=0)
        for _ in range(half_epochs):
            loss = self._local_forward_backward()
            total_loss += loss

            # 梯度掩码: 归零个性化参数 (v_k) 的梯度
            self._apply_grad_mask(is_global_update=True)
            self.optimizer.step()

        return total_loss / (half_epochs * 2)

    # 对应论文中的 GradSelect 步骤 (Algorithm 3)
    def grad_select(self, local_epochs):
        """执行本地训练并更新个性化掩码 m_k。"""
        # 1. 记录训练前的完整模型参数（在 CPU）
        theta_t = _flatten_params(self._get_full_state_dict(cpu=True))

        # ** PARTIAL ** 提取全局参数 u_k^t (用于计算变化幅度)
        u_k_t = theta_t[~self.mask]

        # 2. 交替本地更新
        avg_loss = self._local_alt_update(local_epochs)

        # 3. 记录训练后的完整模型参数（在 CPU）
        theta_t_plus = _flatten_params(self._get_full_state_dict(cpu=True))

        # 4. **核心修改：上传完整的模型张量 (FULL TENSOR)**
        u_k_update_flat = theta_t_plus  # FULL TENSOR, 尺寸: 263489

        # 5. 计算变化幅度：必须使用 PARTIAL TENSOR
        u_k_t_plus_for_gradselect = theta_t_plus[~self.mask]
        u_k_change_magnitude = torch.abs(u_k_t_plus_for_gradselect - u_k_t)

        # 6. GradSelect: 发现新的个性化参数 (其余逻辑不变)

        current_u_k_num = (~self.mask).sum().item()
        p_num = int(self.p_rate * current_u_k_num)

        max_v_k_num = int(self.alpha_max * self.total_params_num)
        current_v_k_num = self.mask.sum().item()
        remaining_capacity = max_v_k_num - current_v_k_num
        p_num = max(0, min(p_num, remaining_capacity))

        m_k_new = self.mask.clone()

        if p_num > 0 and current_u_k_num > 0:
            _, indices_to_convert = torch.topk(u_k_change_magnitude, p_num)

            global_indices_of_u_k = torch.where(~self.mask)[0]
            global_indices_to_personalize = global_indices_of_u_k[indices_to_convert]

            m_k_new[global_indices_to_personalize] = True

        # 返回 FULL TENSOR (u_k^{t+}) 和 FULL MASK (m_k^{t+1})
        return u_k_update_flat, m_k_new, avg_loss

    # set_global_state 逻辑不变，因为它只需要 FULL TENSOR 和 FULL MASK
    def set_global_state(self, global_flat_params, global_mask):
        """接收服务器聚合后的全局模型参数 (\hat{\theta}_g^{t}) 和新的全局掩码 (m_g^{t+1})。"""

        self.mask = global_mask.clone()

        aggregated_state_dict = _unflatten_params(global_flat_params, self.ref_state_dict)

        local_state_dict = self._get_full_state_dict(cpu=True)

        global_param_mask = ~self.mask

        start_idx = 0
        new_local_state_dict = OrderedDict()

        for name, param in local_state_dict.items():
            num_elements = param.numel()
            param_mask = global_param_mask[start_idx:start_idx + num_elements].reshape(param.shape)

            aggregated_param = aggregated_state_dict[name]
            local_param = local_state_dict[name]

            new_param = torch.where(param_mask, aggregated_param, local_param)

            new_local_state_dict[name] = new_param
            start_idx += num_elements

        self._set_full_state_dict(new_local_state_dict)

    def evaluate(self, use_test=False):
        # ... (evaluate 方法保持不变)
        self.encoder.eval()
        self.decoder.eval()

        with torch.no_grad():
            z = self.encoder(self.data.x, self.data.edge_index)

            if use_test:
                pos_edge_index = self.data.test_pos_edge_index
                neg_edge_index = self.data.test_neg_edge_index
            else:
                pos_edge_index = self.data.val_pos_edge_index
                neg_edge_index = self.data.val_neg_edge_index

            pos_pred = self.decoder(z[pos_edge_index[0]], z[pos_edge_index[1]])
            neg_pred = self.decoder(z[neg_edge_index[0]], z[neg_edge_index[1]])

            pred = torch.cat([pos_pred, neg_pred], dim=0).squeeze()
            labels = torch.cat([
                torch.ones(pos_pred.size(0), device=self.device),
                torch.zeros(neg_pred.size(0), device=self.device)
            ]).squeeze()

            pred_label = (torch.sigmoid(pred) > 0.5).float()
            correct = (pred_label == labels).sum().item()
            acc = correct / labels.size(0)

            TP = ((pred_label == 1) & (labels == 1)).sum().item()
            FP = ((pred_label == 1) & (labels == 0)).sum().item()
            FN = ((pred_label == 0) & (labels == 1)).sum().item()

            recall = TP / (TP + FN + 1e-8)
            precision = TP / (TP + FP + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)

        return acc, recall, precision, f1
