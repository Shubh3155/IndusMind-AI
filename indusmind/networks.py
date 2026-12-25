"""Small sequence-to-one models for 30 x 12 FD001 windows."""
import torch
from torch import nn

# Native CPU kernels avoid oneDNN primitive failures on Apple Silicon.
import platform
if platform.system() == "Darwin" and platform.machine() == "arm64":
    torch.backends.mkldnn.enabled = False


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.filter = nn.Sequential(
            nn.ConstantPad1d((2 * dilation, 0), 0),
            nn.Conv1d(width, width, 3, dilation=dilation),
            nn.ReLU(), nn.Dropout(.1))

    def forward(self, x):
        return x + self.filter(x)


class Regressor(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == "TCN":
            self.encoder = nn.Sequential(
                nn.Conv1d(12, 32, 1), *[CausalBlock(32, d) for d in (1, 2, 4, 8)])
        else:
            self.encoder = {"LSTM": nn.LSTM, "GRU": nn.GRU}[name](12, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        if self.name == "TCN":
            last = self.encoder(x.transpose(1, 2))[:, :, -1]
        else:
            last = self.encoder(x)[0][:, -1]
        return self.head(last).squeeze(-1)


NAMES = ("LSTM", "GRU", "TCN")


if __name__ == "__main__":
    print(torch.__version__, "MPS built", torch.backends.mps.is_built(),
          "available", torch.backends.mps.is_available(), flush=True)
    if torch.backends.mps.is_available():
        for name in NAMES:
            net = Regressor(name).to("mps")
            opt = torch.optim.AdamW(net.parameters(), foreach=False)
            loss = net(torch.randn(64, 30, 12, device="mps")).square().mean()
            loss.backward()
            opt.step()
            torch.mps.synchronize()
            print(name, loss.device, loss.item(), flush=True)
