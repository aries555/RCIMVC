import torch.nn as nn
from torch.nn.functional import normalize
import torch


class Encoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.Linear(500, 2000),
            nn.ReLU(),
            nn.Linear(2000, feature_dim),
        )

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, input_dim)
        )

    def forward(self, x):
        return self.decoder(x)


class Network(nn.Module):
    def __init__(self, view, args, input_size, feature_dim, high_feature_dim, class_num, device):
        super(Network, self).__init__()
        self.encoders = []
        self.decoders = []
        for v in range(view):
            self.encoders.append(Encoder(input_size[v], feature_dim).to(device))
            self.decoders.append(Decoder(input_size[v], feature_dim).to(device))
        self.encoders = nn.ModuleList(self.encoders)
        self.decoders = nn.ModuleList(self.decoders)

        # Z --> H
        self.feature_contrastive_module = nn.Sequential(
            nn.Linear(feature_dim, high_feature_dim),
        )
        # Z --> Q
        self.label_contrastive_module = nn.Sequential(
            nn.Linear(feature_dim, class_num),
            nn.Softmax(dim=1)
        )

        self.view = view

        # H --> Z
        self.feature_up_module = nn.Sequential(
            nn.Linear(high_feature_dim, feature_dim),
        )

        latent_dim = args.hidden_dim // 2
        self.act = nn.ReLU(inplace=True)

        # 类别不均衡感知融合的温度 (越大越平滑, 避免赢者通吃)
        self.tau = getattr(args, 'tau', 1.0)

        # H * V --> H
        self.map_layer = nn.Sequential(
            nn.Linear(args.hidden_dim * args.views, args.hidden_dim, bias=True),
            nn.BatchNorm1d(args.hidden_dim),
            self.act,
        )

        # H --> 0.5H --> [多层MLP] --> 0.5H --> H (bottleneck结构增强表达能力)
        self.fusion = nn.Sequential(
            nn.Linear(args.hidden_dim, latent_dim, bias=False),
            nn.BatchNorm1d(latent_dim),
            self.act,
            self._make_layers(latent_dim, latent_dim, self.act, args.mlp_layers, args.use_bn),
            nn.Linear(latent_dim, args.hidden_dim, bias=False),
        )

    def forward_label_p(self, z):
        feature = self.feature_up_module(z)
        label_p = self.label_contrastive_module(feature)
        return label_p

    def _make_layers(self, in_features, out_features, act, num_layers, bn=False):
        layers = nn.ModuleList()
        for _ in range(num_layers):
            layers.append(nn.Linear(in_features, out_features, bias=False))
            if bn:
                layers.append(nn.BatchNorm1d(out_features))
            layers.append(act)
        return nn.Sequential(*layers)

    def imbalance_attention(self, qs):
        """纯伪标签驱动的视图权重 alpha: [B, V]。
        哪个视图能把样本判到少数类(稀有)簇, 就给那个视图更高权重。
        不引入任何可学习参数。
        """
        # 1. 用伪标签(各视图软分配)估计当前 batch 的簇频率 p_k
        Q = torch.stack(qs, dim=0)  # [V, B, C]
        Q_mean = Q.mean(dim=(0, 1)).detach()  # [C]
        # 2. 少数类(稀有簇)权重大: r_k = -log(p_k)
        r = -torch.log(Q_mean + 1e-8)  # [C]
        # 3. 每个视图把该样本判到少数类簇的程度 -> 越能区分少数类得分越高
        s = torch.stack([qs[v].detach() @ r for v in range(self.view)], dim=1)  # [B, V]
        # 4. 视图维 softmax (tau 控制软硬)
        scores = torch.softmax(s / self.tau, dim=1)  # [B, V]
        return scores

    def forwardZ(self, hs, qs):
        scores = self.imbalance_attention(qs)  # [B, V]
        weighted = []
        for v in range(self.view):
            # 乘以 V 使等权时权重为 1, 保持与原拼接量级一致
            w_v = (self.view * scores[:, v]).unsqueeze(1)  # [B, 1]
            weighted.append(w_v * hs[v])
        h = torch.cat(weighted, dim=1)
        commonZ = self.map_layer(h)
        res = commonZ
        commonZ = self.fusion(commonZ)
        commonZ += res
        return commonZ

    def forward(self, xs):
        hs = []
        qs = []
        xrs = []
        zs = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            h = normalize(self.feature_contrastive_module(z), dim=1)
            q = self.label_contrastive_module(z)
            xr = self.decoders[v](z)
            hs.append(h)
            zs.append(z)
            qs.append(q)
            xrs.append(xr)
        commonZ = self.forwardZ(hs, qs)
        label = self.forward_label_p(commonZ)
        return hs, qs, xrs, zs, commonZ, label

    def forward_cluster(self, xs):
        qs = []
        preds = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            q = self.label_contrastive_module(z)
            pred = torch.argmax(q, dim=1)
            qs.append(q)
            preds.append(pred)
        return qs, preds
