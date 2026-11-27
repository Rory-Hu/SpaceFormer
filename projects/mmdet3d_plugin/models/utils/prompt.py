import torch
import torch.nn as nn
import torch.nn.functional as F



# FFCM 模块，包含 FourierUnit 和 Freq_Fusion
class FourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1):
        super(FourierUnit, self).__init__()
        self.groups = groups
        self.conv_layer = torch.nn.Conv2d(in_channels=in_channels * 2, out_channels=out_channels * 2,
                                          kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False)
        self.bn = torch.nn.BatchNorm2d(out_channels * 2)
        self.relu = torch.nn.ReLU(inplace=True)

    def forward(self, x):
        batch, c, h, w = x.size()

        # (batch, c, h, w/2+1, 2)
        ffted = torch.fft.rfft2(x, norm='ortho')
        x_fft_real = torch.unsqueeze(torch.real(ffted), dim=-1)
        x_fft_imag = torch.unsqueeze(torch.imag(ffted), dim=-1)
        ffted = torch.cat((x_fft_real, x_fft_imag), dim=-1)
        # (batch, c, 2, h, w/2+1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view((batch, -1,) + ffted.size()[3:])

        ffted = self.conv_layer(ffted)  # (batch, c*2, h, w/2+1)
        ffted = self.relu(self.bn(ffted))

        ffted = ffted.view((batch, -1, 2,) + ffted.size()[2:]).permute(
            0, 1, 3, 4, 2).contiguous()  # (batch,c, t, h, w/2+1, 2)
        ffted = torch.view_as_complex(ffted)

        output = torch.fft.irfft2(ffted, s=(h, w), norm='ortho')

        return output


class Freq_Fusion(nn.Module):
    def __init__(self, dim, kernel_size=[1, 3, 5, 7], se_ratio=4, local_size=8, scale_ratio=2, spilt_num=4):
        super(Freq_Fusion, self).__init__()
        self.dim = dim
        self.c_down_ratio = se_ratio
        self.size = local_size
        self.dim_sp = dim * scale_ratio // spilt_num
        self.conv_init_1 = nn.Sequential(  # PW
            nn.Conv2d(dim, dim, 1),
            nn.GELU()
        )
        self.conv_init_2 = nn.Sequential(  # DW
            nn.Conv2d(dim, dim, 1),
            nn.GELU()
        )
        # self.conv_mid = nn.Sequential(
        #     nn.Conv2d(dim * 2, dim, 1),
        #     nn.GELU()
        # )
        self.FFC = FourierUnit(self.dim * 2, self.dim * 2)

        self.bn = torch.nn.BatchNorm2d(dim * 2)
        self.relu = torch.nn.ReLU(inplace=True)

    def forward(self, x):
        x_1, x_2 = torch.split(x, self.dim, dim=1)
        x_1 = self.conv_init_1(x_1)
        x_2 = self.conv_init_2(x_2)
        x0 = torch.cat([x_1, x_2], dim=1)
        x = self.FFC(x0) + x0
        x = self.relu(self.bn(x))

        return x


class FFCM(nn.Module):
    def __init__(self, dim, token_mixer_for_gloal=Freq_Fusion, mixer_kernel_size=[1, 3, 5, 7], local_size=8):
        super(FFCM, self).__init__()
        self.dim = dim
        self.mixer_gloal = token_mixer_for_gloal(dim=self.dim, kernel_size=mixer_kernel_size,
                                                  se_ratio=8, local_size=local_size)
        self.ca_conv = nn.Sequential(
            nn.Conv2d(2 * dim, dim, 1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, padding_mode='reflect'),
            nn.GELU()
        )
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim, kernel_size=1),
            nn.Sigmoid()
        )
        self.conv_init = nn.Sequential(  # PW->DW->
            nn.Conv2d(dim, dim * 2, 1),
            nn.GELU()
        )
        self.dw_conv_1 = nn.Sequential(
            nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=3 // 2,
                      groups=self.dim, padding_mode='reflect'),
            nn.GELU()
        )
        self.dw_conv_2 = nn.Sequential(
            nn.Conv2d(self.dim, self.dim, kernel_size=5, padding=5 // 2,
                      groups=self.dim, padding_mode='reflect'),
            nn.GELU()
        )

    def forward(self, x):
        x = self.conv_init(x)
        x = list(torch.split(x, self.dim, dim=1))
        x_local_1 = self.dw_conv_1(x[0])
        x_local_2 = self.dw_conv_2(x[0])
        x_gloal = self.mixer_gloal(torch.cat([x_local_1, x_local_2], dim=1))
        x = self.ca_conv(x_gloal)
        x = self.ca(x) * x
        return x

class PadPrompter(nn.Module):
    def __init__(self, c, w, h, eta=0.3, ffc_module=None):
        super(PadPrompter, self).__init__()
        pad_w = int(eta * w) + 1
        pad_h = int(eta * h) + 1
        feat_h = h
        feat_w = w
        self.ffc_module = ffc_module
        self.base_h = feat_h - 2*pad_h
        self.base_w = feat_w - 2*pad_w
        self.base_c = c

        self.pad_up = nn.Parameter(torch.randn(
            [1, self.base_c, pad_h, feat_w]))
        self.pad_down = nn.Parameter(torch.randn(
            [1, self.base_c, pad_h, feat_w]))
        self.pad_left = nn.Parameter(torch.randn(
            [1, self.base_c, feat_h - 2*pad_h, pad_w]))
        self.pad_right = nn.Parameter(torch.randn(
            [1, self.base_c, feat_h - 2*pad_h, pad_w]))

    def forward(self, x):
        bs, t, n, c, hf, wf = x.size()
        x = x.reshape(bs * t * n, c, hf, wf)  # 将输入展平为 [bs*t*n, c, hf, wf]

        base = x.new_zeros(1, c, self.base_h, self.base_w)
        prompt = torch.cat(
            [self.pad_left, base, self.pad_right], dim=3)
        prompt = torch.cat(
            [self.pad_up, prompt, self.pad_down], dim=2)
        if self.ffc_module is not None:
            prompt = self.ffc_module(prompt)
        prompt = prompt.expand(bs * t * n, -1, -1, -1)
        return (x + prompt).reshape(bs, t, n, c, hf, wf)



# # 下面是使用 FFCM 的 PadPrompter 进行测试的代码
# model = PadPrompter(c=64, w=256, h=256, eta=0.2, ffc_module=FFCM(dim=64))
# input_tensor = torch.randn(1, 1, 1, 64, 256, 256)
# output_tensor = model(input_tensor)

# print(output_tensor.shape)  # 输出检查
