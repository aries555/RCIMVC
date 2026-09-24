import torch
import torch.nn as nn
import math


class Loss(nn.Module):
    def __init__(self, batch_size, class_num, temperature_f, temperature_l, device):
        super(Loss, self).__init__()
        self.batch_size = batch_size
        self.class_num = class_num
        self.temperature_f = temperature_f
        self.temperature_l = temperature_l
        self.device = device

        self.mask = self.mask_correlated_samples(batch_size)
        self.similarity = nn.CosineSimilarity(dim=2)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    def mask_correlated_samples(self, N):
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(N // 2):
            mask[i, N // 2 + i] = 0
            mask[N // 2 + i, i] = 0
        mask = mask.bool()
        return mask

    def forward_feature(self, h_i, h_j):
        N = 2 * self.batch_size
        h = torch.cat((h_i, h_j), dim=0)

        sim = torch.matmul(h, h.T) / self.temperature_f
        sim_i_j = torch.diag(sim, self.batch_size)
        sim_j_i = torch.diag(sim, -self.batch_size)

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        mask = self.mask_correlated_samples(N)
        negative_samples = sim[mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N
        return loss

    # 只加权正对
    def forward_label(self, q_i, q_j, class_freq):
        """
        Args:
            q_i: 视图i的聚类分配概率 [Batch, Class_Num]
            q_j: 视图j的聚类分配概率 [Batch, Class_Num]
            class_freq: 每个类别的频数 [Class_Num]，例如 tensor([1000, 500, 200, ...])
        """
        # 1. 计算熵正则化项 (Entropy Regularization)
        p_i = q_i.sum(0).view(-1)
        p_i /= p_i.sum()
        ne_i = math.log(p_i.size(0)) + (p_i * torch.log(p_i)).sum()

        p_j = q_j.sum(0).view(-1)
        p_j /= p_j.sum()
        ne_j = math.log(p_j.size(0)) + (p_j * torch.log(p_j)).sum()
        entropy = ne_i + ne_j

        # 2. 计算簇级相似度矩阵
        q_i = q_i.t()  # [Class_Num, Batch]
        q_j = q_j.t()  # [Class_Num, Batch]
        N = 2 * self.class_num
        q = torch.cat((q_i, q_j), dim=0)

        sim = self.similarity(q.unsqueeze(1), q.unsqueeze(0)) / self.temperature_l

        # 提取正样本对的相似度
        sim_i_j = torch.diag(sim, self.class_num)
        sim_j_i = torch.diag(sim, -self.class_num)
        positive_clusters = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)

        # 提取负样本对的相似度
        mask = self.mask_correlated_samples(N)
        negative_clusters = sim[mask].reshape(N, -1)

        # 3. 核心修改：根据伪标签频数计算负对数权重
        # 将频数转换为浮点型，防止除零错误，并保证在正确的设备上
        freq = class_freq.float().to(q_i.device)
        # 计算权重: W_k = -log(freq_k / sum(freq))
        # 归一化频数是为了让权重的尺度更合理，避免直接对绝对频数取对数导致数值过大
        freq_prob = freq / freq.sum()
        neg_log_weights = -torch.log(freq_prob + 1e-8)  # 加极小值防止log(0)

        # 4. 将权重应用到正样本上
        # positive_clusters 的形状是 [N, 1]，其中前 class_num 个是 q_i 的簇，后 class_num 个是 q_j 的簇
        # 我们需要将权重分别映射到 q_i 和 q_j 对应的正样本上
        weights_i = neg_log_weights[:self.class_num].unsqueeze(1)  # [Class_Num, 1]
        weights_j = neg_log_weights[:self.class_num].unsqueeze(1)  # [Class_Num, 1]
        cluster_weights = torch.cat((weights_i, weights_j), dim=0)  # [N, 1]

        # 将权重乘到正样本相似度上
        weighted_positive_clusters = positive_clusters * cluster_weights

        # 5. 计算 InfoNCE / NT-Xent 损失
        labels = torch.zeros(N).to(weighted_positive_clusters.device).long()
        logits = torch.cat((weighted_positive_clusters, negative_clusters), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss + entropy
