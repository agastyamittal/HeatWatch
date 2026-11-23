import torch
import torch.nn as nn

config = [(32, 3, 1),
        (64, 3, 2),
        ["B", 1],
        (128, 3, 2),
        ["B", 2],
        (256, 3, 2),
        ["B", 8],
        (512, 3, 2),
        ["B", 8],
        (1024, 3, 2),
        ["B", 4],
        (512, 1, 1),
        (1024, 3, 1),
        "S",
        (256, 1, 1),
        "U",
        (256, 1, 1),
        (512, 3, 1),
        "S",
        (128, 1, 1),
        "U",
        (128, 1, 1),
        (256, 3, 1),
        "S",]

class CnnBlock(nn.Module):
    def __init__(self, ichans, ochans, bnact = True, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(ichans, ochans, bias=not bnact, **kwargs)
        self.bn = nn.BatchNorm2d(ochans)
        self.lrelu = nn.LeakyReLU(0.1)
        self.use_bnact = bnact

    def forward(self, x):
        if self.use_bnact:
            return self.lrelu(self.bn(self.conv(x)))
        else:
            return self.conv(x)
     

class ResidualBlock(nn.Module):
    def __init__(self, chans, use_res = True, repeats = 1):
        super().__init__()
        self.layers = nn.ModuleList()
        for r in range(repeats):
            self.layers += [nn.Sequential(CnnBlock(chans, chans//2, kernel_size=1), CnnBlock(chans//2, chans, kernel_size=3, padding=1))]
        self.use_resid = use_res
        self.num_rep = repeats

    def forward(self, x):
        for layer in self.layers:
            if self.use_resid:
                x = layer(x) + x
            else:
                x = layer(x)
        return x

class ScalePrediction(nn.Module):
    def __init__(self, ichans, num_class):
        super().__init__()
        self.pred = nn.Sequential(CnnBlock(ichans, 2*ichans, kernel_size=3, padding=1), CnnBlock(2*ichans, (num_class+5)*3, bnact=False, kernel_size=1))
        self.num_classes = num_class

    def forward(self, x):
        return self.pred(x).reshape(x.shape[0], 3, self.num_classes+5, x.shape[2], x.shape[3]).permute(0, 1, 3, 4, 2)

class Yolov3(nn.Module):
    def __init__(self, ichans = 3, num_classes=20):
        super().__init__()
        self.num_classes = num_classes
        self.ichans = ichans
        self.layers = self.create_conv_layers()

    def forward(self, x):
        outputs =[]
        route_cons = []
        for layer in self.layers:
            if isinstance(layer, ScalePrediction):
                outputs.append(layer(x))
                continue
            x = layer(x)
            if isinstance(layer, ResidualBlock) and layer.num_rep == 8:
                route_cons.append(x)
            elif isinstance(layer, nn.Upsample):
                x = torch.cat([x, route_cons[-1]], dim=1)
                route_cons.pop()
        return outputs

    def create_conv_layers(self):
        layers = nn.ModuleList()
        ichans = self.ichans

        for m in config:
            if isinstance(m, tuple):
                ochans, kernel_size, stride = m
                layers.append(CnnBlock(ichans, ochans, kernel_size=kernel_size, stride=stride, padding= 1 if kernel_size==3 else 0))
                ichans = ochans
            elif isinstance(m, list):
                num_reps = m[1]
                layers.append(ResidualBlock(ichans, repeats=num_reps))
            elif isinstance(m, str):
                if m == "S":
                    layers += [ResidualBlock(ichans, use_res=False, repeats=1), CnnBlock(ichans, ichans//2, kernel_size=1), ScalePrediction(ichans//2, num_class=self.num_classes)]
                    ichans = ichans//2
                elif m == "U":
                    layers.append(nn.Upsample(scale_factor=2))
                    ichans=ichans*3
        return layers


if __name__ == "__main__":
    num_classes = 20
    IMAGE_SIZE = 416
    model = Yolov3(num_classes=num_classes)
    x = torch.randn((2, 3, IMAGE_SIZE, IMAGE_SIZE))
    out = model(x)
    assert model(x)[0].shape == (2, 3, IMAGE_SIZE//32, IMAGE_SIZE//32, num_classes + 5)
    assert model(x)[1].shape == (2, 3, IMAGE_SIZE//16, IMAGE_SIZE//16, num_classes + 5)
    assert model(x)[2].shape == (2, 3, IMAGE_SIZE//8, IMAGE_SIZE//8, num_classes + 5)
    print("Success!")