import math
import os
from typing import Any, Optional

import numpy as np
import robocasa
from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceCounterToCabinet

# v23 hardcoded hyperparameters
_REACH_MULT    = 2.0
_GRASP_MULT    = 4.0
_PLACE_MULT    = 15.0
_IN_BOWL_MULT  = 20.0
_SUCCESS_BONUS = 100.0
_DECAY_START   = 250

_BOWL_VEL_PENALTY     = 0.1
_BOWL_CONTACT_PENALTY = 0.3
_BOWL_FALL_PENALTY    = 0.5
_SMOOTH_COEFF         = 0.05
_JERK_COEFF           = 0.02


class MyPnPCounterToBowl(PickPlaceCounterToCabinet):
    """PnPCounterToBowl — reward function v8, hyperparams v23 (hardcoded)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("layout_ids", [1])
        kwargs.setdefault("style_ids", [1])
        self.custom_seed: int = kwargs.get("seed", 0) or 0
        self.initial_obj_z: Optional[float] = None
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------
    # Object placement
    # ------------------------------------------------------------------

    def _get_obj_cfgs(self) -> list[dict]:
        base = os.path.join(robocasa.models.assets_root, "objects", "objaverse")
        return [
            dict(
                name="obj",
                obj_groups=os.path.join(base, "apple", "apple_1", "model.xml"),
                graspable=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(ref=self.cab),
                    size=(0.60, 0.30),
                    pos=(0.0, -0.5),
                    offset=(0.0, 0.05),
                ),
            ),
            dict(
                name="distr_counter",
                obj_groups=os.path.join(base, "bowl", "bowl_1", "model.xml"),
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(ref=self.cab),
                    size=(1.0, 0.30),
                    pos=(0.0, 1.0),
                    offset=(0.0, -0.05),
                ),
            ),
        ]

    def _get_placement_initializer(self, cfg_list: list, z_offset: float = 0.01):
        sampler = super()._get_placement_initializer(cfg_list, z_offset)
        if cfg_list and cfg_list[0].get("type") == "fixture":
            rng = np.random.default_rng(seed=self.custom_seed)
            sampler.rng = rng
            if hasattr(sampler, "samplers"):
                for s in sampler.samplers.values():
                    s.rng = rng
        return sampler

    # ------------------------------------------------------------------
    # Contact helpers
    # ------------------------------------------------------------------

    def _apple_in_bowl(self) -> bool:
        apple_id = self.obj_body_id["obj"]
        bowl_id  = self.obj_body_id["distr_counter"]
        has_contact = False
        for i in range(self.sim.data.ncon):
            c  = self.sim.data.contact[i]
            b1 = self.sim.model.geom_bodyid[c.geom1]
            b2 = self.sim.model.geom_bodyid[c.geom2]
            if (b1 == apple_id and b2 == bowl_id) or (b1 == bowl_id and b2 == apple_id):
                has_contact = True
                break
        if not has_contact:
            return False
        apple_pos = self.sim.data.body_xpos[apple_id]
        bowl_pos  = self.sim.data.body_xpos[bowl_id]
        return float(np.linalg.norm(apple_pos[:2] - bowl_pos[:2])) < 0.04

    def _robot_contacts_bowl(self) -> bool:
        bowl_id  = self.obj_body_id["distr_counter"]
        apple_id = self.obj_body_id["obj"]
        for i in range(self.sim.data.ncon):
            c     = self.sim.data.contact[i]
            b1    = self.sim.model.geom_bodyid[c.geom1]
            b2    = self.sim.model.geom_bodyid[c.geom2]
            if b1 == bowl_id or b2 == bowl_id:
                other = b2 if b1 == bowl_id else b1
                if other == apple_id:
                    continue
                if "robot" in self.sim.model.body_id2name(other).lower():
                    return True
        return False

    def _robot_contacts_apple(self) -> bool:
        apple_id = self.obj_body_id["obj"]
        for i in range(self.sim.data.ncon):
            c     = self.sim.data.contact[i]
            b1    = self.sim.model.geom_bodyid[c.geom1]
            b2    = self.sim.model.geom_bodyid[c.geom2]
            if b1 == apple_id or b2 == apple_id:
                other = b2 if b1 == apple_id else b1
                if "robot" in self.sim.model.body_id2name(other).lower():
                    return True
        return False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self, **kwargs):
        self.initial_obj_z: Optional[float]       = None
        self._bowl_initial_z: Optional[float]     = None
        self._prev_action: Optional[np.ndarray]   = None
        self._was_grasped: bool                   = False
        self._was_lifted: bool                    = False
        self._was_in_bowl: bool                   = False
        self._gave_success_bonus: bool            = False
        self._steps_released_in_bowl: int         = 0
        self._steps_out_of_bowl: int              = 0
        self._rstep: int                          = 0
        self._last_reward_info: dict[str, float]  = {}
        return super().reset(**kwargs)

    def set_curriculum(
        self,
        grasp_mult: float,
        lift_mult: float,
        place_mult: Optional[float] = None,
    ) -> None:
        self._curriculum_grasp_mult: float = grasp_mult
        self._curriculum_lift_mult: float = lift_mult
        if place_mult is not None:
            self._curriculum_place_mult: float = place_mult

    def step(self, action):
        obs, reward, done, info = super().step(action)
        info.update(self._last_reward_info)
        if self._gave_success_bonus:
            done = True
        return obs, reward, done, info

    # ------------------------------------------------------------------
    # Reward — v8 with v23 params
    # ------------------------------------------------------------------

    def reward(self, action=None) -> float:
        self._rstep += 1

        obj_pos     = self.sim.data.body_xpos[self.obj_body_id["obj"]]
        gripper_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]]
        bowl_pos    = self.sim.data.body_xpos[self.obj_body_id["distr_counter"]]
        eef_name    = self.sim.model.site_id2name(self.robots[0].eef_site_id["right"])
        obj_name    = self.sim.model.body_id2name(self.obj_body_id["obj"])
        hand_vel    = self.sim.data.get_site_xvelp(eef_name)
        obj_vel     = self.sim.data.get_body_xvelp(obj_name)

        if self.initial_obj_z is None:
            self.initial_obj_z = float(obj_pos[2])

        z_gain:           float = max(0.0, float(obj_pos[2]) - self.initial_obj_z)
        dist_gripper_obj: float = float(np.linalg.norm(gripper_pos - obj_pos))
        dist_xy:          float = float(np.linalg.norm(obj_pos[:2] - bowl_pos[:2]))
        z_capped:         float = min(z_gain, 0.2)

        arm_contacts_bowl:    bool = self._robot_contacts_bowl()
        apple_in_bowl:        bool = self._apple_in_bowl()
        robot_contacts_apple: bool = self._robot_contacts_apple()

        obj_speed: float = float(np.linalg.norm(obj_vel))
        vel_diff:  float = float(np.linalg.norm(hand_vel - obj_vel))
        grasp_vel: float = float(np.exp(-10.0 * dist_gripper_obj) * np.exp(-1.5 * vel_diff))
        moving:    bool  = obj_speed > 0.01 or z_gain > 0.03
        grasp:     float = grasp_vel * (1.0 if moving else 0.0)
        grasped:   bool  = grasp > 0.7

        if grasped:
            self._was_grasped = True
        if grasped and z_gain > 0.03:
            self._was_lifted = True

        grasp_mult: float = getattr(self, "_curriculum_grasp_mult", _GRASP_MULT)
        place_mult: float = getattr(self, "_curriculum_place_mult", _PLACE_MULT)

        # cosine decay: full signal for first _DECAY_START steps, then decays to 0
        if self._rstep < _DECAY_START:
            decay: float = 1.0
        else:
            decay = 0.5 * (1.0 + math.cos(math.pi * (self._rstep - _DECAY_START) / (self.horizon - _DECAY_START)))

        r_reach: float = float(np.exp(-2.5 * dist_gripper_obj)) * _REACH_MULT * decay
        r_grasp: float = grasp_mult * grasp * decay if grasped else 0.0
        r_place: float = (
            place_mult
            * float(np.exp(-dist_xy))
            * float(np.tanh(z_capped * 6.0))
            * float(np.exp(-max(0.0, z_gain - 0.2) * 5))
            * decay
        ) if grasped else 0.0

        # apple released into bowl (robot no longer touching either)
        in_bowl_released: bool = (
            apple_in_bowl and self._was_lifted
            and not robot_contacts_apple and not arm_contacts_bowl
        )
        if in_bowl_released:
            self._steps_released_in_bowl += 1
            self._steps_out_of_bowl = 0
        elif self._was_in_bowl:
            self._steps_out_of_bowl += 1
            if self._steps_out_of_bowl > 5:
                self._steps_released_in_bowl = 0
                self._was_in_bowl = False
        else:
            self._steps_released_in_bowl = 0

        if self._steps_released_in_bowl > 0:
            self._was_in_bowl = True

        r_in_bowl: float = _IN_BOWL_MULT * min(self._steps_released_in_bowl, 15)

        r_success: float = 0.0
        if self._steps_released_in_bowl >= 15 and not self._gave_success_bonus:
            r_success = _SUCCESS_BONUS
            self._gave_success_bonus = True

        r_smooth: float = -_SMOOTH_COEFF * decay * float(np.dot(action, action)) if action is not None else 0.0
        r_jerk: float = 0.0
        if action is not None and self._prev_action is not None:
            delta = np.asarray(action) - self._prev_action
            r_jerk = -_JERK_COEFF * decay * float(np.dot(delta, delta))
        if action is not None:
            self._prev_action = np.asarray(action, dtype=np.float32)

        bowl_body_name = self.sim.model.body_id2name(self.obj_body_id["distr_counter"])
        bowl_vel_vec   = self.sim.data.get_body_xvelp(bowl_body_name)
        if self._bowl_initial_z is None:
            self._bowl_initial_z = float(bowl_pos[2])
        bowl_fell: bool = float(bowl_pos[2]) < self._bowl_initial_z - 0.15
        r_bowl: float = (
            -_BOWL_VEL_PENALTY     * decay * min(float(np.linalg.norm(bowl_vel_vec)), 1.0)
            - _BOWL_CONTACT_PENALTY * decay * float(arm_contacts_bowl)
            - (_BOWL_FALL_PENALTY if bowl_fell else 0.0)
        )

        total: float = r_reach + r_grasp + r_place + r_in_bowl + r_success + r_bowl + r_smooth + r_jerk

        self._last_reward_info = {
            "r_reach":   r_reach,
            "r_grasp":   r_grasp,
            "r_place":   r_place,
            "r_in_bowl": r_in_bowl,
            "r_success": r_success,
            "r_bowl":    r_bowl,
            "r_smooth":  r_smooth,
            "r_jerk":    r_jerk,
            "r_total":   total,
        }

        return total
