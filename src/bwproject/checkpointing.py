from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn


def _has_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> bool:
    return any(key.startswith("module.") for key in state_dict)


def _target_has_module_prefix(module: nn.Module) -> bool:
    return any(key.startswith("module.") for key in module.state_dict())


def _strip_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.removeprefix("module.") if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def _add_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key if key.startswith("module.") else f"module.{key}": value
        for key, value in state_dict.items()
    }


def load_state_dict_compatible(module: nn.Module, state_dict: Mapping[str, torch.Tensor], strict: bool = True) -> None:
    try:
        module.load_state_dict(state_dict, strict=strict)
        return
    except RuntimeError as original_error:
        source_has_prefix = _has_module_prefix(state_dict)
        target_has_prefix = _target_has_module_prefix(module)

        if source_has_prefix and not target_has_prefix:
            module.load_state_dict(_strip_module_prefix(state_dict), strict=strict)
            return
        if not source_has_prefix and target_has_prefix:
            module.load_state_dict(_add_module_prefix(state_dict), strict=strict)
            return

        raise original_error
