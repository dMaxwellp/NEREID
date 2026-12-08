# Modified for NEREID-MD integration.
import torch.nn as nn
import torch.nn.functional as F

BN_MOMENTUM = 0.1

class ConvBnReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1, bias=False):
        super().__init__()
        if padding == 'same':
            pad = (kernel_size - 1) // 2
        else:
            pad = padding
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=pad,
                              groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.03)
        self.ReLU = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.ReLU(self.bn(self.conv(x)))

class UHRnet(nn.Module):
    def __init__(self, num_classes = 12):
        super(UHRnet, self).__init__()
        from .backbone import UHRNet
        self.backbone       = UHRNet()
        last_inp_channels   = int(1024)

        # if backbone == 'UHRNet_W48':
        #     from backbone import UHRNet_W48
        #     self.backbone       = UHRNet_W48()
        #     last_inp_channels   = int(744)

        self.head = nn.Sequential()
        self.head.add_module("conv_1",
            ConvBnReLU(in_channels=last_inp_channels, out_channels=last_inp_channels, kernel_size=1, stride=1, padding=0, bias=True),
        )
        self.head.add_module("cls",
            nn.Conv2d(in_channels=last_inp_channels, out_channels=num_classes, kernel_size=1, stride=1, padding=0)
        )

    def forward(self, inputs):
        H, W = inputs.size(2), inputs.size(3)
        x = self.backbone(inputs)
        x = self.head(x)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)
        return x

# if __name__ == '__main__':
#     x = torch.randn(1, 3, 224, 224)
#     net  = UHRnet()
#     x = net(x)
