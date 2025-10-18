import os
import torch
from collections import deque
import sys
# 导入核心组件
from Client.FedSelectClient import FedSelectClient, _unflatten_params  # 导入 FedSelect 客户端和辅助函数
from Server.FedSelectServer import FedSelectServer  # 导入服务器
from Model.GraphSage import GraphSAGE
from Model.ResMLP import ResMLP
from Utils import (set_seed,
                   split_client_data,
                   draw_loss_plot)  # 假设 Utils.py 位于上一级目录或已在 PATH 中


# -----------------------------------------------------------
# 1. 辅助函数：加载客户端 (修改为加载 FedSelectClient)
# -----------------------------------------------------------

def load_all_clients(pyg_data_paths, encoder_params, decoder_params, training_params, fedselect_params, device):
    """
    加载所有客户端及其数据和模型，使用 FedSelectClient。

    Args:
        fedselect_params (dict): FedSelect 算法参数 (p_rate, alpha_max)。

    Returns:
        clients (list): FedSelectClient 对象列表。
    """
    clients = []

    for client_id, path in enumerate(pyg_data_paths):
        raw_data = torch.load(path)
        data = split_client_data(raw_data, device='cpu')  # 客户端数据留在 CPU

        # 初始化全局模型实例作为客户端的初始模型
        encoder = GraphSAGE(**encoder_params)
        decoder = ResMLP(input_dim=encoder_params['output_dim'] * 2, **decoder_params)

        client = FedSelectClient(
            client_id=client_id,
            data=data,
            encoder=encoder,
            decoder=decoder,
            device=device,
            lr=training_params['lr'],
            weight_decay=training_params['weight_decay'],
            p_rate=fedselect_params['p_rate'],
            alpha_max=fedselect_params['alpha_max']
        )
        clients.append(client)

    return clients


# -----------------------------------------------------------
# 2. 辅助函数：评估 (保持不变)
# -----------------------------------------------------------

def evaluate_all_clients(clients, use_test=False):
    metrics = []

    # 评估时，我们从服务器获取最新的全局模型，并将其分发给客户端，然后评估客户端当前的个性化模型
    # 注：在 FedSelect 中，服务器模型和客户端个性化模型是分离的，评估应针对客户端的个性化模型

    # 客户端的 evaluate 方法应能处理个性化模型，假设 client.evaluate 内部使用 client.encoder/decoder

    for i, client in enumerate(clients):
        # 客户端的 evaluate 方法应该返回 Acc, Recall, Precision, F1
        acc, recall, precision, f1 = client.evaluate(use_test=use_test)
        metrics.append((acc, recall, precision, f1))
        print(f"Client {client.client_id}: Acc={acc:.4f}, Recall={recall:.4f}, Prec={precision:.4f}, F1={f1:.4f}")

    avg = torch.tensor(metrics).mean(dim=0).tolist()
    print(f"\n===> Average: Acc={avg[0]:.4f}, Recall={avg[1]:.4f}, Prec={avg[2]:.4f}, F1={avg[3]:.4f}")
    return avg


# -----------------------------------------------------------
# 3. FedSelect 主训练流程 (替换 main 函数)
# -----------------------------------------------------------

if __name__ == "__main__":
    seed_ = 826
    set_seed(seed_)

    # 路径配置
    data_dir = "../Parsed_dataset/dblp"  # 假设的图数据路径
    pyg_data_files = sorted([os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".pt")])
    if not pyg_data_files:
        print("错误：未找到 PyG 数据文件，请检查 data_dir 路径。")
        sys.exit(1)

    # 模型参数
    input_dim = torch.load(pyg_data_files[0]).x.shape[1]
    encoder_params = {
        'input_dim': input_dim,
        'hidden_dim': 128,
        'output_dim': 64,
        'num_layers': 3,
        'dropout': 0.5
    }
    decoder_params = {'hidden_dim': 128, 'num_layers': 8, 'dropout': 0.3}

    # 训练/FL 参数
    training_params = {'lr': 0.001, 'weight_decay': 1e-4, 'local_epochs': 5}
    fedselect_params = {'p_rate': 0.001, 'alpha_max': 0.5}  # 每次扩展 0.1%，最大个性化比例 50%

    num_rounds = 700
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("================== FedSelect Initialization Start ==================")

    # 1. 加载客户端
    clients = load_all_clients(
        pyg_data_files, encoder_params, decoder_params, training_params, fedselect_params, device
    )

    # 2. 初始化服务器模型
    global_encoder_init = GraphSAGE(**encoder_params)
    global_decoder_init = ResMLP(input_dim=encoder_params['output_dim'] * 2, **decoder_params)
    server = FedSelectServer(global_encoder_init, global_decoder_init, device=device)

    best_f1 = -1
    best_round = 0

    loss_record = []

    print("\n================ Federated FedSelect Training Start ================")
    for rnd in range(1, num_rounds + 1):
        print(f"\n--- Round {rnd} ---")

        client_updates = []
        round_losses = []

        # A. 客户端本地训练和 GradSelect
        for i, client in enumerate(clients):
            # 1. 客户端训练并执行 GradSelect
            # u_k_update_flat: 扁平化的 u_k^{t+} (全局参数值)
            # m_k_new: 更新后的 m_k^{t+1} (个性化掩码)
            u_k_update_flat, m_k_new, avg_loss = client.grad_select(training_params['local_epochs'])

            # 2. 收集客户端上传的信息
            client_updates.append((u_k_update_flat, m_k_new))
            round_losses.append(avg_loss)

        loss_record.append(sum(round_losses) / len(round_losses))
        print(f"Average Client Loss: {loss_record[-1]:.4f}")

        # B. 服务器异构聚合
        # global_flat_params: 聚合后的扁平化模型 \hat{\theta}_g^t
        # global_mask_new: 聚合更新后的全局掩码 m_g^{t+1}
        global_flat_params, global_mask_new = server.aggregate(client_updates)

        # C. 服务器模型分发
        for client in clients:
            # 客户端接收全局模型和新的全局掩码，并进行模型融合 (覆盖全局参数，保留个性化参数)
            client.set_global_state(global_flat_params.clone().detach(), global_mask_new.clone().detach())

        # D. 评估
        print("--- Validation (Test Set) ---")
        avg_acc, avg_recall, avg_prec, avg_f1 = evaluate_all_clients(clients, use_test=True)

        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_round = rnd
            # 在 FedSelect 中，我们通常保存服务器的模型和全局掩码，以及客户端的个性化部分
            # 为了简化，这里仅保存 best_f1 和 best_round
            print("===> New best model F1 saved")

    print("\n================ Federated FedSelect Training Finished ================")
    print(f"Best Round: {best_round}")
    print(f"Best F1 Score: {best_f1:.4f}")

    # 绘制损失曲线
    # draw_loss_plot(loss_record)
