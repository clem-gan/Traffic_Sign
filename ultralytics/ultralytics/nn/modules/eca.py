import torch
import torch.nn as nn


class ECA(nn.Module):
    """
    Efficient Channel Attention
    """

    def __init__(self, c, k_size=3):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.conv = nn.Conv1d(
            1,
            1,
            kernel_size=k_size,
            padding=(k_size - 1) // 2,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()


    def forward(self, x):

        # b,c,h,w
        y = self.avg_pool(x)

        # b,c,1,1 -> b,1,c
        y = self.conv(
            y.squeeze(-1)
             .transpose(-1, -2)
        )

        y = self.sigmoid(y)

        # b,1,c -> b,c,1,1
        y = y.transpose(-1, -2).unsqueeze(-1)

        return x * y.expand_as(x)


class ECARes(nn.Module):
    """Residual ECA with identity initialization: x * (1 + tanh(conv(pool(x)))).

    The Conv1d kernel is zero-initialized, so at step 0 the gate is exactly 1 and
    the module is an identity map — pretrained features reach Detect unperturbed.
    Same parameter count as ECA (one k_size Conv1d kernel, no bias).
    """

    def __init__(self, c, k_size=3):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.conv = nn.Conv1d(
            1,
            1,
            kernel_size=k_size,
            padding=(k_size - 1) // 2,
            bias=False
        )
        nn.init.zeros_(self.conv.weight)

    def forward(self, x):

        # b,c,h,w
        y = self.avg_pool(x)

        # b,c,1,1 -> b,1,c
        y = self.conv(
            y.squeeze(-1)
             .transpose(-1, -2)
        )

        y = torch.tanh(y)

        # b,1,c -> b,c,1,1
        y = y.transpose(-1, -2).unsqueeze(-1)

        return x * (1 + y)