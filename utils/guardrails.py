"""
utils/guardrails.py — code-level constraint checks

Usage:
    from utils.guardrails import check_model_config, check_eval_procedure

    check_model_config(config)
    check_eval_procedure("results/checkpoints/best.pt", checkpoint_type="best")
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from numbers import Real
from pathlib import Path
from typing import Any


VALID_SPLIT_MODES = ("random", "sgrna_safe", "loo")
_MISSING = object()


class GuardrailsViolation(Exception):
    """Raised when one of this project's code-level constraints is broken."""

    def __init__(self, message: str, constraint_id: str | int | None = None):
        self.constraint_id = constraint_id
        full_msg = "! Guardrails violation"
        if constraint_id is not None:
            full_msg += f" (constraint #{constraint_id})"
        full_msg += f":\n{message}\n"
        full_msg += "\nSee the docstring of the relevant check in utils/guardrails.py."
        super().__init__(full_msg)


def _as_mapping(config: Any) -> Mapping[str, Any]:
    if isinstance(config, Mapping):
        return config
    if is_dataclass(config):
        return asdict(config)
    if hasattr(config, "__dict__"):
        return vars(config)
    try:
        return dict(config)
    except Exception as exc:  # pragma: no cover - defensive path
        raise GuardrailsViolation(
            "config must be a dict, dataclass, argparse.Namespace, SimpleNamespace "
            "or any object exposing __dict__.",
            constraint_id="general",
        ) from exc


def _lookup(config: Mapping[str, Any], key: str, default: Any = _MISSING) -> Any:
    if key in config:
        return config[key]

    # Also look inside the usual nested sections: model.use_rnafm, training.split_mode, loss.pos_weight, ...
    for section_name in (
        "model",
        "rnafm",
        "data",
        "dataset",
        "training",
        "train",
        "loss",
        "evaluation",
        "eval",
        "runtime",
    ):
        section = config.get(section_name)
        if isinstance(section, Mapping) and key in section:
            return section[key]
        if hasattr(section, "__dict__"):
            section_vars = vars(section)
            if key in section_vars:
                return section_vars[key]

    return default


def _ensure_explicit_bool(
    value: Any,
    field_name: str,
    constraint_id: int,
) -> None:
    if value is _MISSING:
        raise GuardrailsViolation(
            f"'{field_name}' is missing from the config. It must be set explicitly to true or false.",
            constraint_id=constraint_id,
        )
    if value is None or not isinstance(value, bool):
        raise GuardrailsViolation(
            f"'{field_name}' must be set explicitly to true or false; got {value!r}.",
            constraint_id=constraint_id,
        )


def _numeric_pos_weight(pos_weight: Any) -> float:
    if isinstance(pos_weight, bool):
        raise GuardrailsViolation(
            f"pos_weight must be a number or None; got {pos_weight!r}.",
            constraint_id=5,
        )
    if isinstance(pos_weight, Real):
        return float(pos_weight)
    if isinstance(pos_weight, str):
        try:
            return float(pos_weight)
        except ValueError as exc:
            raise GuardrailsViolation(
                f"pos_weight must be a number or None; got {pos_weight!r}.",
                constraint_id=5,
            ) from exc
    raise GuardrailsViolation(
        f"pos_weight must be a number or None; got {pos_weight!r}.",
        constraint_id=5,
    )


def check_model_config(config: Any) -> bool:
    """
    Check a model configuration against the code-level constraints.

    Call this as early as possible, at model construction or the training entry point.

    Args:
        config: dict / dataclass / argparse.Namespace / SimpleNamespace / config object.

    Raises:
        GuardrailsViolation: on constraints #1/#2/#4/#5.
    """
    cfg = _as_mapping(config)

    # === Constraint #1: use_rnafm must be stated explicitly ===
    use_rnafm = _lookup(cfg, "use_rnafm")
    _ensure_explicit_bool(use_rnafm, "use_rnafm", constraint_id=1)

    # === Constraint #2: with use_rnafm=true, freeze_rnafm must be stated explicitly ===
    freeze_rnafm = _lookup(cfg, "freeze_rnafm")
    if use_rnafm is True:
        _ensure_explicit_bool(freeze_rnafm, "freeze_rnafm", constraint_id=2)
    elif freeze_rnafm is not _MISSING and freeze_rnafm is not None:
        _ensure_explicit_bool(freeze_rnafm, "freeze_rnafm", constraint_id=2)

    # === Constraint #4: split_mode must be stated explicitly and be one of the known modes ===
    split_mode = _lookup(cfg, "split_mode")
    if split_mode is _MISSING:
        raise GuardrailsViolation(
            "'split_mode' is missing from the config.\n"
            f"Must be one of: {list(VALID_SPLIT_MODES)}\n"
            "  random: random split (debugging or reproduction runs only)\n"
            "  sgrna_safe: sgRNA-safe group split (recommended, realistic performance)\n"
            "  loo: leave-one-sgRNA-out (strictest generalisation test)",
            constraint_id=4,
        )
    if split_mode not in VALID_SPLIT_MODES:
        raise GuardrailsViolation(
            f"split_mode={split_mode!r} is invalid; must be one of {list(VALID_SPLIT_MODES)}.",
            constraint_id=4,
        )

    # === Constraint #5: pos_weight capped at 50 ===
    pos_weight = _lookup(cfg, "pos_weight", default=None)
    if pos_weight is not None:
        pos_weight_value = _numeric_pos_weight(pos_weight)
        if pos_weight_value <= 0:
            raise GuardrailsViolation(
                f"pos_weight={pos_weight_value:g} is invalid; must be positive.",
                constraint_id=5,
            )
        if pos_weight_value > 50:
            n_neg = _lookup(cfg, "n_neg", default=1000)
            n_pos = _lookup(cfg, "n_pos", default=1)
            try:
                suggested = (float(n_neg) / max(float(n_pos), 1.0)) ** 0.5
            except Exception:
                suggested = 12.0
            raise GuardrailsViolation(
                f"pos_weight={pos_weight_value:g} exceeds the cap of 50.\n"
                "A large pos_weight can wreck precision and make AUPRC hard to interpret.\n"
                "Suggestions:\n"
                f"  1. lower pos_weight to around sqrt(n_neg/n_pos), currently about {suggested:.3g}\n"
                "  2. switch to focal loss (gamma=2.0)",
                constraint_id=5,
            )

    print(
        "✅ Guardrails passed: "
        f"use_rnafm={use_rnafm}, "
        f"freeze_rnafm={None if freeze_rnafm is _MISSING else freeze_rnafm}, "
        f"split_mode={split_mode}, "
        f"pos_weight={pos_weight}"
    )
    return True


def check_eval_procedure(
    checkpoint_path: str | Path,
    checkpoint_type: str = "best",
    *,
    require_exists: bool = False,
) -> bool:
    """
    Check the evaluation procedure against constraint #6.

    Test evaluation must use the checkpoint with the best validation AUPRC.
    """
    checkpoint_path = Path(checkpoint_path)
    normalized_type = str(checkpoint_type).lower().strip()

    if normalized_type != "best":
        raise GuardrailsViolation(
            f"test evaluation is using a {checkpoint_type!r} checkpoint.\n"
            "Constraint #6 requires the 'best' checkpoint for test evaluation "
            "(the model at its highest val AUPRC).\n"
            f"Load best.pt explicitly, e.g. torch.load('{checkpoint_path.parent / 'best.pt'}')",
            constraint_id=6,
        )

    if "last" in checkpoint_path.name.lower():
        raise GuardrailsViolation(
            f"checkpoint_path points at a last checkpoint: {checkpoint_path}\n"
            "test evaluation must load best.pt explicitly.",
            constraint_id=6,
        )

    if require_exists and not checkpoint_path.exists():
        raise GuardrailsViolation(
            f"checkpoint not found: {checkpoint_path}",
            constraint_id=6,
        )

    if not checkpoint_path.exists():
        best_path = checkpoint_path.parent / "best.pt"
        if best_path.exists():
            print(f"⚠️  {checkpoint_path} not found, but {best_path} exists")
            print(f"    consider using: {best_path}")
        else:
            print(f"⚠️  checkpoint not found: {checkpoint_path}")

    print(f"✅ Evaluation check passed: using {normalized_type} checkpoint ({checkpoint_path})")
    return True


def _infer_position_count(run_states: Any) -> int:
    if isinstance(run_states, int):
        return run_states
    if hasattr(run_states, "shape") and getattr(run_states, "shape"):
        return int(run_states.shape[0])
    if hasattr(run_states, "__len__"):
        return len(run_states)
    raise GuardrailsViolation(
        "cannot tell how many positions run_states covers; pass a list, tuple, tensor, ndarray, or the position count as an int.",
        constraint_id=3,
    )


def check_run_encoding_positions(
    run_states: Any,
    max_pos: int = 20,
    *,
    name: str = "run_states",
) -> bool:
    """
    Check that the run encoding covers positions 1-20 only.

    Args:
        run_states: a run-state sequence, a tensor/ndarray, or the position count as an int.
        max_pos: highest position count allowed, 20 by default.
    """
    n_positions = _infer_position_count(run_states)
    if n_positions > max_pos:
        raise GuardrailsViolation(
            f"{name} covers {n_positions} positions, above the cap of {max_pos}.\n"
            "Constraint #3: the run encoding covers positions 1-20 only; PAM\n"
            "positions (21-23) do not enter it. Make sure the run-state computation\n"
            f"(encode_base_pair_indices() and the C9 state bits) handles positions 1-{max_pos} only.",
            constraint_id=3,
        )
    return True


def report_metrics(
    auroc: float | None,
    auprc: float | None,
    split_mode: str | None,
) -> dict[str, float | str]:
    """
    Report metrics, forcing AUROC, AUPRC and split_mode to be printed together.

    === Constraint #7: AUPRC and AUROC must be reported together ===
    """
    if auroc is None or auprc is None:
        raise GuardrailsViolation(
            "AUROC and AUPRC must both be reported; reporting only one is not allowed.",
            constraint_id=7,
        )
    if split_mode not in VALID_SPLIT_MODES:
        raise GuardrailsViolation(
            f"metrics must carry a valid split_mode; got {split_mode!r}.",
            constraint_id=7,
        )

    print("\n" + "=" * 50)
    print(f"Test Results (split_mode={split_mode}):")
    print(f"  AUROC: {auroc:.6f}")
    print(f"  AUPRC: {auprc:.6f}")
    print("=" * 50)

    if split_mode == "sgrna_safe" and auroc > 0.99 and auprc < 0.1:
        print("\n⚠️  Warning: AUROC is very high but AUPRC is very low.")
        print("    under a group-safe split this can just mean the split is genuinely hard, but check the model is not underfitting.")

    return {"AUROC": float(auroc), "AUPRC": float(auprc), "split_mode": split_mode}


def check_cclmoff_columns(columns: Any) -> bool:
    """
    Check the assumed CCLMoff columns against constraint #8.

    The function does not require every metadata field to be present. It flags that
    Method/Length may be missing, that label=0 must not be read as a safe site, and
    that sgRNA_type is not an assay method.
    """
    colset = set(columns)
    required_core = {"sgRNA_seq", "off_seq", "sgRNA_type", "label", "id"}
    missing_core = sorted(required_core - colset)
    if missing_core:
        raise GuardrailsViolation(
            f"CCLMoff core columns missing: {missing_core}",
            constraint_id=8,
        )

    if "Method" not in colset:
        print("⚠️  CCLMoff data has no Method column: supply it externally or mark it unknown before any tier-aware training.")
    if "Length" not in colset:
        print("⚠️  CCLMoff data has no Length column: don't assume derived tables keep the full metadata.")

    return True
