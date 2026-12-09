from typing import Any
from omegaconf import OmegaConf


def validate_choice(value: Any, *choices: Any) -> Any:
    if value not in choices:
        allowed = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"Expected one of {allowed}, got {value!r}.")
    return value


def register_default_resolvers() -> None:
    OmegaConf.register_new_resolver("validate_choice", validate_choice, replace=True)
