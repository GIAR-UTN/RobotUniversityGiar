"""Antagonistic joint action: two outputs ("muscles") per joint.

Every actuated joint is driven by a pair of policy outputs, interleaved in
the action vector as ``[j0_agonist, j0_antagonist, j1_agonist, ...]``. Each
raw output becomes a muscle activation in (0, 1) through a sigmoid, and the
joint's position target is the DIFFERENCE between the two:

    a_ag  = sigmoid(raw_ag)        a_ant = sigmoid(raw_ant)
    target = mid + half_range * (a_ag - a_ant)

    a_ag == a_ant          -> target = mid, the middle of the joint's travel
    a_ag -> 1, a_ant -> 0  -> target -> upper soft limit
    a_ag -> 0, a_ant -> 1  -> target -> lower soft limit

``mid``/``half_range`` come from the entity's SOFT joint limits (the hard
limits scaled by ``soft_joint_pos_limit_factor``), so a fully contracted
muscle parks the joint just short of its stop, never on it.

Why (José, 2026-12-05): an animal moves each limb with a pair of opposing
muscles, and its fastest protective reflex -- pulling a foot off an ember
before the eyes find it -- is exactly "switch the activation to the
antagonist". Giving the policy that structure, instead of one signed target
per joint, should make withdrawal and other spontaneous, whole-body
behaviours easier to learn. The same rule applies to legs, waist, arms and
the Revo 2 fingers.

The common mode (a_ag + a_ant, co-contraction) does not change the target
here. In an animal it sets the joint's stiffness; this action leaves it
free so that a later version can map it to the per-motor kp that Unitree's
rt/lowcmd already accepts, without changing the action layout.

There is no hidden per-joint offset: equal outputs always mean mid-range.
Starting in a sane pose is the network's job -- ``home_raw_bias()`` gives
the output-layer bias that makes a fresh policy (zero hidden output) hold
the configured home pose, and mjlab_train.py applies it to fresh runs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.actuator import TransmissionType
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

# |a_ag - a_ant| for the home-pose bias is kept below this, so no muscle of a
# fresh policy starts deep in the sigmoid's flat tail (gradient ~0).
_MAX_HOME_DIFF = 0.95


@dataclass(kw_only=True)
class AntagonistJointPositionActionCfg(ActionTermCfg):
    actuator_names: tuple[str, ...] | list[str]
    """Joints (via their actuators), in policy order. Two outputs each."""

    preserve_order: bool = True

    def build(self, env: ManagerBasedRlEnv) -> "AntagonistJointPositionAction":
        return AntagonistJointPositionAction(self, env)


def decode(raw: torch.Tensor, mid: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """[..., 2n] raw muscle outputs -> [..., n] joint position targets.

    Pure function, shared with the real-robot runner so sim and hardware
    decode the ONNX output identically."""
    act = torch.sigmoid(raw.reshape(*raw.shape[:-1], -1, 2))
    return mid + half * (act[..., 0] - act[..., 1])


def encode_home(home: torch.Tensor, mid: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Inverse of ``decode`` with symmetric co-contraction: the [2n] raw
    outputs (b, -b per joint) whose decode is ``home``. a_ag - a_ant =
    sig(b) - sig(-b) = tanh(b / 2)."""
    d = ((home - mid) / half).clamp(-_MAX_HOME_DIFF, _MAX_HOME_DIFF)
    b = 2.0 * torch.atanh(d)
    return torch.stack([b, -b], dim=-1).reshape(*home.shape[:-1], -1)


class AntagonistJointPositionAction(ActionTerm):
    cfg: AntagonistJointPositionActionCfg
    _entity: Entity

    def __init__(self, cfg: AntagonistJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        joint_ids, joint_names = self._entity.find_joints_by_actuator_names(cfg.actuator_names)
        if cfg.preserve_order:
            order = {n: i for i, n in enumerate(joint_names)}
            wanted = [n for n in cfg.actuator_names if n in order]
            if len(wanted) == len(joint_names):
                joint_ids = [joint_ids[order[n]] for n in wanted]
                joint_names = wanted
        self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
        self._joint_names = list(joint_names)
        n = len(joint_ids)

        limits = self._entity.data.soft_joint_pos_limits[:, self._joint_ids]  # [B, n, 2]
        self._mid = (limits[..., 0] + limits[..., 1]) * 0.5
        self._half = (limits[..., 1] - limits[..., 0]) * 0.5

        self._raw_actions = torch.zeros(self.num_envs, 2 * n, device=self.device)
        self._targets = self._mid.clone()

    # ActionTerm API.

    @property
    def action_dim(self) -> int:
        return 2 * len(self._joint_names)

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def joint_names(self) -> list[str]:
        return self._joint_names

    @property
    def joint_ids(self) -> torch.Tensor:
        return self._joint_ids

    @property
    def targets(self) -> torch.Tensor:
        """Last decoded joint position targets [B, n]."""
        return self._targets

    @property
    def activations(self) -> torch.Tensor:
        """Muscle activations [B, n, 2] (agonist, antagonist), each in (0, 1)."""
        return torch.sigmoid(self._raw_actions.view(self.num_envs, -1, 2))

    @property
    def mid(self) -> torch.Tensor:
        return self._mid

    @property
    def half_range(self) -> torch.Tensor:
        return self._half

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self._targets = decode(self._raw_actions, self._mid, self._half)

    def apply_actions(self) -> None:
        encoder_bias = self._entity.data.encoder_bias[:, self._joint_ids]
        self._entity.set_joint_position_target(self._targets - encoder_bias, joint_ids=self._joint_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._raw_actions[env_ids] = 0.0

    # Warm start.

    def home_raw_bias(self) -> torch.Tensor:
        """[2n] raw outputs that hold the entity's default pose (env 0's limits)."""
        home = self._entity.data.default_joint_pos[0, self._joint_ids]
        return encode_home(home, self._mid[0], self._half[0])
