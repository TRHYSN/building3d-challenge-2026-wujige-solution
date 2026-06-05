import torch.nn as nn

from bwproject.checkpointing import load_state_dict_compatible


def test_load_state_dict_compatible_strips_module_prefix_for_bare_model():
    source = nn.Linear(2, 3)
    target = nn.Linear(2, 3)
    state_dict = {f"module.{key}": value for key, value in source.state_dict().items()}

    load_state_dict_compatible(target, state_dict)

    assert target.state_dict()["weight"].equal(source.state_dict()["weight"])
    assert target.state_dict()["bias"].equal(source.state_dict()["bias"])


def test_load_state_dict_compatible_adds_module_prefix_for_wrapped_model():
    source = nn.Linear(2, 3)
    target = nn.DataParallel(nn.Linear(2, 3))

    load_state_dict_compatible(target, source.state_dict())

    assert target.module.state_dict()["weight"].cpu().equal(source.state_dict()["weight"])
    assert target.module.state_dict()["bias"].cpu().equal(source.state_dict()["bias"])
