import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, build_conv_layer
from mmcv.utils import Registry, build_from_cfg
from mmdet.models.backbones.resnet import BasicBlock
from torch.cuda.amp.autocast_mode import autocast

DepthNet = Registry('depthnet')


def build_depthnet(cfg, default_args=None):
    """Builder for transformer encoder and transformer decoder."""
    return build_from_cfg(cfg, DepthNet, default_args)


class _ASPPModule(nn.Module):
    def __init__(self, inplanes, planes, kernel_size, padding, dilation,
                 BatchNorm):
        super(_ASPPModule, self).__init__()
        self.atrous_conv = nn.Conv2d(inplanes,
                                     planes,
                                     kernel_size=kernel_size,
                                     stride=1,
                                     padding=padding,
                                     dilation=dilation,
                                     bias=False)
        self.bn = BatchNorm(planes)
        self.relu = nn.ReLU()

        self._init_weight()

    def forward(self, x):
        x = self.atrous_conv(x)
        x = self.bn(x)

        return self.relu(x)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class ASPP(nn.Module):
    def __init__(self, inplanes, mid_channels=256, BatchNorm=nn.BatchNorm2d):
        super(ASPP, self).__init__()

        dilations = [1, 6, 12, 18]

        self.aspp1 = _ASPPModule(inplanes,
                                 mid_channels,
                                 1,
                                 padding=0,
                                 dilation=dilations[0],
                                 BatchNorm=BatchNorm)
        self.aspp2 = _ASPPModule(inplanes,
                                 mid_channels,
                                 3,
                                 padding=dilations[1],
                                 dilation=dilations[1],
                                 BatchNorm=BatchNorm)
        self.aspp3 = _ASPPModule(inplanes,
                                 mid_channels,
                                 3,
                                 padding=dilations[2],
                                 dilation=dilations[2],
                                 BatchNorm=BatchNorm)
        self.aspp4 = _ASPPModule(inplanes,
                                 mid_channels,
                                 3,
                                 padding=dilations[3],
                                 dilation=dilations[3],
                                 BatchNorm=BatchNorm)

        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(inplanes, mid_channels, 1, stride=1, bias=False),
            BatchNorm(mid_channels),
            nn.ReLU(),
        )
        self.conv1 = nn.Conv2d(int(mid_channels * 5),
                               mid_channels,
                               1,
                               bias=False)
        self.bn1 = BatchNorm(mid_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self._init_weight()

    def forward(self, x):
        """
        Args:
            x: (B, C_in, H, W)
        Returns:
            x: (B, C, H, W)
        """
        x1 = self.aspp1(x)      # (B, C, H, W)
        x2 = self.aspp2(x)      # (B, C, H, W)
        x3 = self.aspp3(x)      # (B, C, H, W)
        x4 = self.aspp4(x)      # (B, C, H, W)
        x5 = self.global_avg_pool(x)    # (B, C, 1, 1)
        x5 = F.interpolate(x5,
                           size=x4.size()[2:],
                           mode='bilinear',
                           align_corners=True)      # (B, C, H, W)
        x = torch.cat((x1, x2, x3, x4, x5), dim=1)      # (B, 5*C, H, W)

        x = self.conv1(x)   # (B, C, H, W)
        x = self.bn1(x)
        x = self.relu(x)

        return self.dropout(x)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class Mlp(nn.Module):
    def __init__(self,
                 in_features,
                 hidden_features=None,
                 out_features=None,
                 act_layer=nn.ReLU,
                 drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class SELayer(nn.Module):
    def __init__(self, channels, act_layer=nn.ReLU, gate_layer=nn.Sigmoid):
        super().__init__()
        self.conv_reduce = nn.Conv2d(channels, channels, 1, bias=True)
        self.act1 = act_layer()
        self.conv_expand = nn.Conv2d(channels, channels, 1, bias=True)
        self.gate = gate_layer()

    def forward(self, x, x_se):
        """
        Args:
            x: (B, C, H, W)
            x_se: (B, C, 1, 1)
        Returns:

        """
        x_se = self.conv_reduce(x_se)
        x_se = self.act1(x_se)
        x_se = self.conv_expand(x_se)
        return x * self.gate(x_se)



@DepthNet.register_module()
class CameraAwareDepthNet(nn.Module):
    def __init__(self, in_channels, mid_channels, context_channels, depth_channels, num_params1=18,semantic_channels=2,
                 num_params2=16, with_depth_correction=False, with_context_encoder=False, fix_alpha=None,
                 with_pgd=False):
        super(CameraAwareDepthNet, self).__init__()
        self.in_channels = in_channels
        self.depth_channels = depth_channels
        self.mid_channels = mid_channels
        self.fix_alpha = fix_alpha
        self.reduce_conv = ConvModule(
            in_channels=in_channels,
            out_channels=mid_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            conv_cfg=dict(type='Conv2d'),
            norm_cfg=dict(type='BN2d'),
        )
        self.depth_mlp = Mlp(num_params2, mid_channels, mid_channels)
        self.depth_se = SELayer(mid_channels)
        self.bn = nn.BatchNorm1d(16)
        self.depth_head0= TaskHead(mid_channels, mid_channels, mid_channels, return_feat=False)
        self.depth_head1 = TaskHead(mid_channels, mid_channels, mid_channels)
        # self.semantic_head1 = TaskHead(mid_channels, mid_channels, semantic_channels)
        self.semantic_head0 = TaskHead(mid_channels, mid_channels, semantic_channels, return_feat=False)
        self.aspp = ASPP(mid_channels, mid_channels)
        self.mtd = MultiTaskDistillationModule(mid_channels)
        # self.context_conv0 = nn.Sequential(
        #     nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(mid_channels), 
        #     nn.ReLU(inplace=True)
        # ) 
        # self.context_conv1 = nn.Sequential(
        #     nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(mid_channels), 
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(mid_channels, context_channels, kernel_size=1, stride=1, padding=0)
        # ) 
        if with_depth_correction:
            self.depth_stem = nn.Sequential(
                BasicBlock(mid_channels, mid_channels),
                BasicBlock(mid_channels, mid_channels),
                BasicBlock(mid_channels, mid_channels),
                ASPP(mid_channels, mid_channels),
            )
            self.depth_prob_conv = nn.Sequential(
                build_conv_layer(cfg=dict(
                    type='DCN',
                    in_channels=mid_channels,
                    out_channels=mid_channels,
                    kernel_size=3,
                    padding=1,
                    groups=4,
                    im2col_step=128,
                )),
                nn.BatchNorm2d(mid_channels),
                nn.Conv2d(mid_channels, depth_channels,
                          kernel_size=1, stride=1, padding=0)
            )
        else:
            self.depth_stem = torch.nn.Identity()
            self.depth_prob_conv = nn.Conv2d(
                mid_channels, depth_channels, kernel_size=1, stride=1, padding=0)

        self.with_pgd = with_pgd
        if self.with_pgd:
            if self.fix_alpha is not None:
                self.fuse_lambda = torch.tensor(self.fix_alpha).cuda()
            else:
                self.fuse_lambda = nn.Parameter(torch.tensor(10e-5))

            self.depth_direct_conv = nn.Sequential(
                build_conv_layer(cfg=dict(
                    type='DCN',
                    in_channels=mid_channels,
                    out_channels=mid_channels,
                    kernel_size=3,
                    padding=1,
                    groups=4,
                    im2col_step=128,
                )),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(),
                nn.Conv2d(mid_channels, 1, kernel_size=1, stride=1, padding=0)
            )
    def get_mlp_input(self, intrinsics, extrinsics):
        # 提取内参矩阵中的元素
        intrinsics = intrinsics / 1e3
        fx = intrinsics[:, :, 0, 0]  # 焦距 f_x
        fy = intrinsics[:, :, 1, 1]  # 焦距 f_y
        cx = intrinsics[:, :, 0, 2]  # 主点 x 坐标
        cy = intrinsics[:, :, 1, 2]  # 主点 y 坐标

            # 提取外参矩阵中的元素
        r11 = extrinsics[:, :, 0, 0]  # R[0, 0]
        r12 = extrinsics[:, :, 0, 1]  # R[0, 1]
        r13 = extrinsics[:, :, 0, 2]  # R[0, 2]
        t1 = extrinsics[:, :, 0, 3]   # T[0]

        r21 = extrinsics[:, :, 1, 0]  # R[1, 0]
        r22 = extrinsics[:, :, 1, 1]  # R[1, 1]
        r23 = extrinsics[:, :, 1, 2]  # R[1, 2]
        t2 = extrinsics[:, :, 1, 3]   # T[1]

        r31 = extrinsics[:, :, 2, 0]  # R[2, 0]
        r32 = extrinsics[:, :, 2, 1]  # R[2, 1]
        r33 = extrinsics[:, :, 2, 2]  # R[2, 2]
        t3 = extrinsics[:, :, 2, 3]   # T[2]

        # 使用 torch.stack 拼接所有特征
        mlp_input = torch.stack([
            fx, fy, cx, cy,       # 内参部分
            r11, r12, r13, t1,    # 外参部分 - 第一行
            r21, r22, r23, t2,    # 外参部分 - 第二行
            r31, r32, r33, t3     # 外参部分 - 第三行
        ], dim=-1)  # 按最后一个维度拼接
        B, N_view = intrinsics.shape[:2]
        mlp_input = mlp_input.view(B * N_view, -1)
        return mlp_input
    def forward(self, x, intrinsics, extrinsics):
        """
        Args:
            x: img feature map  (B*N_view, C, H, W)
            intrinsics: (B, N_view, 3, 3)
            extrinsics: (B, N_view, 4, 4)
        Returns:
            depth:  (B*N_view, D, H, W)
            context: (B*N_view, C_context, H, W)
        """
        B, N_view = intrinsics.shape[:2]
        #[2, 6, 3, 3]->[2, 6, 2, 3]取内参矩阵前两行，第三行是[0, 0, 1]
        # intrinsics = intrinsics[..., :2, :]  # 6
        #对内参进行归一化操作
        # mlp_input = intrinsics / 1e3
        #对特征图进行3x3卷积和归一化操作[12.,256, 20, 50]
        mlp_input = self.get_mlp_input(intrinsics, extrinsics)
        x = self.reduce_conv(x)
        #[2, 6, 2, 3]->[12, 6]
        mlp_input = mlp_input.view(B * N_view, -1)
        
        mlp_input = self.bn(mlp_input)
        #[12 ,6]->[12, 256]->[12, 256, 1, 1]
        depth_se = self.depth_mlp(mlp_input)[..., None, None]
        #先对内参做1x1卷积256个通道，再做relu激活，再做1x1卷积，再过sigmoid得到[12, 256, 20, 50]
        #return x*depth_se [12, 256, 20, 50]
        x = self.aspp(x)

        depth = self.depth_se(x, depth_se)  # (B*N_view, C_mid, H, W)
        depth_feat = self.depth_head0(depth)
        semantic_feat = self.semantic_head0(x)
        # x = self.context_conv0(x)
        # x = self.context_conv1(x)
        depth_feat = self.mtd(depth_feat, semantic_feat)

        depth = self.depth_head1(depth_feat, return_feat=False)
        # semantic1 = self.semantic_head1(semantic_feat, return_feat=False)


        if not self.with_pgd:
            depth_stem = self.depth_stem(depth)
            depth_prob = self.depth_prob_conv(
                depth_stem)  # (B*N_view, D, H, W)
            return depth_prob, x
        else:
            #[12, 256, 20, 50]->[12, 256, 20, 50]
            depth_stem = self.depth_stem(depth)
            #深度可分离卷积操作 [12, 256, 20, 50]->[12, 16, 20, 50]
            #预测的是深度概率分布
            depth_prob = self.depth_prob_conv(depth_stem)
            #[12, 256, 20, 50]->[12, 1, 20, 50]
            #预测的是逐像素点的深度值
            depth_direct = self.depth_direct_conv(depth_stem)

            return depth_prob, x, depth_direct
class SABlock(nn.Module):
    """ Spatial attention block """
    def __init__(self, in_channels, out_channels):
        super(SABlock, self).__init__()
        self.attention = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                                        nn.Sigmoid())
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)

    def forward(self, x, y):
        return torch.mul(self.conv(x), self.attention(y))
    
class MultiTaskDistillationModule(nn.Module):
    """
        Perform Multi-Task Distillation
        We apply an attention mask to features from other tasks and
        add the result as a residual.
    """
    def __init__(self,  channels):
        super(MultiTaskDistillationModule, self).__init__()
        # self.depth2sem = SABlock(channels, channels)
        self.sem2depth = SABlock(channels, channels)

    def forward(self, depth, sem):
        depth_new = depth + self.sem2depth(sem, depth)
        # sem_new = sem + self.depth2sem(depth, sem)
        return depth_new

class TaskHead(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels,return_feat=True):
        super(TaskHead, self).__init__()
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.decoder = nn.Sequential(
            BasicBlock(mid_channels, mid_channels),
            BasicBlock(mid_channels, mid_channels),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1), 
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        ) 
        if return_feat:
            self.head = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, feat, return_feat=True):
        if return_feat:
            feat = self.decoder(feat)
            return feat 
        else:

            return self.head(self.decoder(feat))

class TaskFPN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(TaskFPN, self).__init__()
        self.reduce_conv = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.self_attention = SABlock(out_channels, out_channels)
    
    def forward(self, feat0, feat1):
        feat0 = self.reduce_conv(F.interpolate(feat0, scale_factor=2, mode='bilinear'))
        feat0_new = feat0 + self.self_attention(feat1, feat0)
        return feat0_new
    
@DepthNet.register_module()    
class MSCThead(nn.Module):
    def __init__(self,
                 in_channels=[512, 512],
                 mid_channels=[512, 256],
                 depth_channels=118,
                 semantic_channels=2,
                 context_channels=80,
                ):
        super(MSCThead, self).__init__()
        # preprocess
        self.reduce_conv0 =  nn.Sequential(
                nn.Conv2d(in_channels[0], mid_channels[0], kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(mid_channels[0]), nn.ReLU(inplace=True))
        self.reduce_conv1 =  nn.Sequential(
                nn.Conv2d(in_channels[1], mid_channels[1], kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(mid_channels[1]), nn.ReLU(inplace=True))
        self.bn = nn.BatchNorm1d(16)
        self.scale0_mlp = Mlp(16, mid_channels[0], mid_channels[0])
        self.scale1_mlp = Mlp(16, mid_channels[1], mid_channels[1])
        self.scale0_se = SELayer(mid_channels[0])
        self.scale1_se = SELayer(mid_channels[1])
        self.aspp = ASPP(mid_channels[0], mid_channels[0])
        # stage one
        self.depth_head0= TaskHead(mid_channels[0], mid_channels[0], depth_channels)
        self.semantic_head0 = TaskHead(mid_channels[0], mid_channels[0], semantic_channels)
        self.context_conv0 = nn.Sequential(
            nn.Conv2d(mid_channels[0], mid_channels[0], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(mid_channels[0]), 
            nn.ReLU(inplace=True)
        ) 
        # combine information
        self.mtd = MultiTaskDistillationModule(mid_channels[0])
        self.depth_fpn = TaskFPN(mid_channels[0], mid_channels[1])
        self.semantic_fpn = TaskFPN(mid_channels[0], mid_channels[1])
        self.context_fpn = TaskFPN(mid_channels[0], mid_channels[1])
        # stage two
        self.depth_head1 = TaskHead(mid_channels[1], mid_channels[1], depth_channels)
        self.semantic_head1 = TaskHead(mid_channels[1], mid_channels[1], semantic_channels)
        self.context_conv1 = nn.Sequential(
            nn.Conv2d(mid_channels[1], mid_channels[1], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(mid_channels[1]), 
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels[1], context_channels, kernel_size=1, stride=1, padding=0)
        ) 
    
    @autocast(False)
    def forward(self, x, mlp_input):
        # preprocess
        B, N, C, H, W = x[0].shape
        scale0_feat = x[0].view(B * N, C, H, W).float()
        B, N, C, H, W = x[1].shape
        scale1_feat = x[1].view(B * N, C, H, W).float()
        mlp_input = self.bn(mlp_input.reshape(-1, mlp_input.shape[-1]))
        scale0_feat = self.reduce_conv0(scale0_feat)
        scale1_feat = self.reduce_conv1(scale1_feat)
        scale0_se = self.scale0_mlp(mlp_input)[..., None, None]
        scale1_se = self.scale1_mlp(mlp_input)[..., None, None]
        scale0_feat = self.scale0_se(scale0_feat, scale0_se)
        scale1_feat = self.scale1_se(scale1_feat, scale1_se)
        scale0_feat = self.aspp(scale0_feat)
        # stage one
        depth0, depth_feat = self.depth_head0(scale0_feat)
        semantic0, semantic_feat = self.semantic_head0(scale0_feat)
        context_feat = self.context_conv0(scale0_feat)
        # combine information
        depth_feat, semantic_feat = self.mtd(depth_feat, semantic_feat)
        depth_feat = self.depth_fpn(depth_feat, scale1_feat)
        semantic_feat = self.semantic_fpn(semantic_feat, scale1_feat)
        context_feat = self.context_fpn(context_feat, scale1_feat)
        # stage two
        depth1 = self.depth_head1(depth_feat, return_feat=False)
        semantic1 = self.semantic_head1(semantic_feat, return_feat=False)
        context1 = self.context_conv1(context_feat)
        return (depth1, semantic1, context1, depth0, semantic0)

