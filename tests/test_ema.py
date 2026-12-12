"""C10: model EMA lagged ~18 epochs on small datasets and copied BN running stats raw while the
weights were averaged. Here: warm-up min(d, (1+t)/(10+t)) and EMA on float buffers too."""

import pytest
import torch
from torch import nn

from aumambafer.engine.ema import ModelEMA


def _net():
    net = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 2))
    net[2].requires_grad_(False)  # a frozen layer is not shadowed
    return net


def test_c10_decay_warmup():
    ema = ModelEMA(_net(), decay=0.9995, warmup=True)
    assert ema.decay_at(0) == pytest.approx(0.1)
    assert ema.decay_at(10) == pytest.approx(11 / 20)
    assert ema.decay_at(10**6) == 0.9995
    assert ModelEMA(_net(), decay=0.9995, warmup=False).decay_at(0) == 0.9995


def test_c10_weights_and_bn_buffers_are_averaged():
    net = _net()
    ema = ModelEMA(net, decay=0.9, warmup=False)
    w0 = net[0].weight.detach().clone()
    rm0 = net[1].running_mean.clone()
    with torch.no_grad():
        net[0].weight.add_(1.0)
        net[1].running_mean.add_(2.0)
        net[1].num_batches_tracked += 5
    ema.update(net)
    torch.testing.assert_close(ema.shadow["0.weight"], 0.9 * w0 + 0.1 * (w0 + 1))
    torch.testing.assert_close(ema.shadow["1.running_mean"], 0.9 * rm0 + 0.1 * (rm0 + 2))
    assert ema.shadow["1.num_batches_tracked"] == net[1].num_batches_tracked  # integers copied
    assert not any(k.startswith("2.") for k in ema.shadow)  # frozen layer not shadowed


def test_c10_copy_to_and_swap_round_trip():
    net = _net()
    ema = ModelEMA(net, decay=0.5, warmup=False)
    live = {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        net[0].weight.add_(1.0)
    ema.update(net)
    after_update = {k: v.clone() for k, v in net.state_dict().items()}
    with ema.swap_into(net):
        torch.testing.assert_close(net[0].weight, ema.shadow["0.weight"])
    for k, v in net.state_dict().items():
        torch.testing.assert_close(v, after_update[k])  # live weights restored
    target = _net()
    target.load_state_dict(live)
    ema.copy_to(target)
    torch.testing.assert_close(target[0].weight, ema.shadow["0.weight"])
    torch.testing.assert_close(target[2].weight, live["2.weight"])  # frozen untouched


def test_ema_state_dict_round_trip():
    net = _net()
    ema = ModelEMA(net, decay=0.9995)
    ema.update(net)
    other = ModelEMA(_net(), decay=0.9995)
    other.load_state_dict(ema.state_dict())
    assert other.num_updates == 1
    torch.testing.assert_close(other.shadow["0.weight"], ema.shadow["0.weight"])
