import torch
import torch.nn as nn


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.conv(x)



class UNet(nn.Module):

    def __init__(self):

        super().__init__()


        self.down1 = DoubleConv(3, 64)

        self.pool1 = nn.MaxPool2d(2)


        self.down2 = DoubleConv(64, 128)

        self.pool2 = nn.MaxPool2d(2)


        self.bridge = DoubleConv(128, 256)


        self.up1 = nn.ConvTranspose2d(
            256,
            128,
            kernel_size=2,
            stride=2
        )

        self.conv1 = DoubleConv(256, 128)


        self.up2 = nn.ConvTranspose2d(
            128,
            64,
            kernel_size=2,
            stride=2
        )

        self.conv2 = DoubleConv(128, 64)


        self.final = nn.Conv2d(
            64,
            1,
            kernel_size=1
        )


    def forward(self, x):

        d1 = self.down1(x)

        p1 = self.pool1(d1)


        d2 = self.down2(p1)

        p2 = self.pool2(d2)


        bridge = self.bridge(p2)


        up1 = self.up1(bridge)

        merge1 = torch.cat([up1, d2], dim=1)

        c1 = self.conv1(merge1)


        up2 = self.up2(c1)

        merge2 = torch.cat([up2, d1], dim=1)

        c2 = self.conv2(merge2)


        output = self.final(c2)

        return output