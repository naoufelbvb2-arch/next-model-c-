"""DormantPoolController implementing serialized, saturation/stagnation-gated wake-up."""

from __future__ import annotations

from collections.abc import Sequence

from .network_config import NetworkConfig

_UNIT: float = 1.0


class DormantPoolController:
    """Manages global wake-up policy, cooldown, confirmation streak, and layer serialization.

    Follows Spec Section 4.1 verbatim:
      - Global cooldown timer (`cooldown_remaining`)
      - Global single-layer maturing lock (never wake while any hidden layer is MATURING)
      - Sustained error confirmation (`high_error_streak >= t_confirm` while E_out > theta_wake)
      - Layer eligibility via saturation fraction (`S_sat_frac >= theta_sat_frac`) or
        stagnation fallback (`stagnation_counter >= t_stagnate`)
      - Strict single-layer selection: highest saturation fraction, tie-breaking to
        smallest hidden layer index (closest to input).
    """

    def __init__(self, config: NetworkConfig) -> None:
        if not isinstance(config, NetworkConfig):
            raise TypeError(f"config must be a NetworkConfig, got {type(config).__name__}.")
        self._config: NetworkConfig = config
        self.cooldown_remaining: int = 0
        self.high_error_streak: int = 0
        self.stagnation_counter: int = 0
        self.best_error_window: float | None = None

    @property
    def config(self) -> NetworkConfig:
        return self._config

    def on_wake(self) -> None:
        """Reset timers and start global cooldown after a wake batch is triggered."""
        self.cooldown_remaining = self._config.t_cooldown
        self.high_error_streak = 0
        self.stagnation_counter = 0
        self.best_error_window = None

    def evaluate(
        self,
        output_error_ema: float,
        dormant_counts: Sequence[int],
        maturing_counts: Sequence[int],
        saturation_fractions: Sequence[float],
    ) -> tuple[int, str] | None:
        """Observe one post-update step and optionally return (hidden_layer_idx, trigger).

        Returns None if no wake-up should occur on this step.
        """
        cfg = self._config
        n_hidden = len(dormant_counts)
        if n_hidden == 0:
            return None

        # Condition 1a: Global cooldown active.
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            self._reset_error_windows()
            return None

        # Condition 1b: Strict layer serialization — block if ANY hidden cell is MATURING.
        if any(c > 0 for c in maturing_counts):
            self._reset_error_windows()
            return None

        # Condition 2: Sustained confirmed output error deficit.
        if output_error_ema <= cfg.theta_wake:
            self._reset_error_windows()
            return None

        self.high_error_streak += 1
        if self.best_error_window is None:
            self.best_error_window = output_error_ema
            self.stagnation_counter = 0
        elif output_error_ema <= self.best_error_window * (_UNIT - cfg.delta_imp):
            self.best_error_window = output_error_ema
            self.stagnation_counter = 0
        else:
            self.stagnation_counter += 1

        if self.high_error_streak < cfg.t_confirm:
            return None

        # Condition 3 & layer eligibility: dormant pool > 0 AND (saturated OR stagnated).
        stagnated = self.stagnation_counter >= cfg.t_stagnate
        eligible: list[int] = []
        for idx in range(n_hidden):
            if dormant_counts[idx] <= 0:
                continue
            if saturation_fractions[idx] >= cfg.theta_sat_frac or stagnated:
                eligible.append(idx)

        if not eligible:
            return None

        # Pick single layer: highest saturation_fraction, tie-break to smallest index.
        chosen_idx = max(eligible, key=lambda idx: (saturation_fractions[idx], -idx))
        trigger = (
            "saturation"
            if saturation_fractions[chosen_idx] >= cfg.theta_sat_frac
            else "stagnation"
        )
        return chosen_idx, trigger

    def _reset_error_windows(self) -> None:
        self.high_error_streak = 0
        self.stagnation_counter = 0
        self.best_error_window = None
