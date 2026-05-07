"""
Custom TurnOnMicrowave environment with modified reward function.

This class inherits from the original RoboCasa TurnOnMicrowave environment
and allows you to customize the reward function without modifying the
original robocasa or skrl packages.

Usage:
    from env import MyMicrowavePressButton
    
    env = MyPnPCounterToCab(
        robots="PandaOmron",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["robot0_agentview_center"],
        camera_heights=128,
        camera_widths=128,
        control_freq=20,
        reward_shaping=True,
    )
"""

import sys
import os
import robocasa
# Add robocasa to path if not already there
robocasa_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'robocasa')
if robocasa_path not in sys.path:
    sys.path.insert(0, robocasa_path)

from robocasa.environments.kitchen.atomic.kitchen_microwave import TurnOnMicrowave
import numpy as np

class MyMicrowavePressButton(TurnOnMicrowave):
    """
    MicrowavePressButton (turn_on) avec reward stagé custom.
    On hérite de TurnOnMicrowave pour éviter le conflit sur 'behavior'.
    """

    def __init__(self, **kwargs):
        if 'layout_ids' not in kwargs:
            kwargs['layout_ids'] = [1]
        if 'style_ids' not in kwargs:
            kwargs['style_ids'] = [1]
        self.custom_seed = kwargs.get('seed', 0)
        super().__init__(**kwargs)

    def _get_microwave(self):
        """Retourne le fixture microwave de la scène."""
        for name, fixture in self.fixtures.items():
            if "microwave" in name.lower():
                return fixture
        raise RuntimeError("Microwave fixture non trouvé !")


    def step(self, action):
        obs, reward, done, info = super().step(action)
        info.update(self._last_reward_info)
        
        return obs, reward, done, info

    def reset(self, **kwargs):
        self._last_reward_info: dict[str, float] = {}
        return super().reset(**kwargs)

    def reward(self, action=None):
        microwave = self._get_microwave()
        button_id = self.sim.model.geom_name2id(
        "{}start_button".format(microwave.naming_prefix)
        )
        button_pos  = self.sim.data.geom_xpos[button_id]
        gripper_pos = self.sim.data.site_xpos[              # pylint: disable=no-member
            self.robots[0].eef_site_id["right"]
        ]
        to_button=button_pos-gripper_pos
        microwave_mat = self.sim.data.body_xmat[            # pylint: disable=no-member
        self.sim.model.body_name2id(microwave.root_body)
        ].reshape(3, 3)
        approach_axis = microwave_mat[:, 0]
        dist_axiale  = float(np.dot(to_button, approach_axis))
        button_distance_euclidienne = np.linalg.norm(to_button)
        r_reach = 0.7 * np.exp(-3 * button_distance_euclidienne)
       
        cone_angle_tan = np.tan(np.radians(30))
        dist_radiale = float(np.linalg.norm(to_button - dist_axiale * approach_axis))
        in_cone = (dist_axiale > 0) and (dist_radiale < cone_angle_tan * dist_axiale)
        r_cone = 0.0
        
        if in_cone:  
            angle_ratio = dist_radiale / max(dist_axiale * cone_angle_tan, 1e-6)
            angle_ratio = np.clip(angle_ratio, 0.0, 1.0)
            r_cone = 2 * (1.0 - angle_ratio) * np.exp(-3 * button_distance_euclidienne)
        
        
        r_success = 20.0 if self._check_success() else 0.0  
        
        self._last_reward_info = {
            "r_reach":   r_reach,
            "r_cone":   r_cone,
            "r_success": r_success,
        }
          
        return r_reach+r_cone+r_success


    #pour que le robot trouve le bouton fonction ajoutée
    def _get_observations(self, **kwargs):
        obs = super()._get_observations(**kwargs)
        
        microwave = self._get_microwave()
        button_id = self.sim.model.geom_name2id(
            "{}start_button".format(microwave.naming_prefix)
        )
        button_pos  = self.sim.data.geom_xpos[button_id]
        gripper_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]]
        gripper_mat = self.sim.data.site_xmat[self.robots[0].eef_site_id["right"]].reshape(3, 3)
        obs["button_pos"] = button_pos                 
        obs["button_to_gripper"] = gripper_pos - button_pos 
        obs["gripper_forward"]   = -gripper_mat[:, 0]
        return obs

    def _post_action(self, action):
        '''récupération de la distance de la pince par rapport au bouton'''
        reward, done, info = super()._post_action(action)
        
        # Ajouter la distance dans info pour le callback
        microwave = self._get_microwave()
        button_id = self.sim.model.geom_name2id(
            "{}start_button".format(microwave.naming_prefix)
        )
        button_pos  = self.sim.data.geom_xpos[button_id]
        gripper_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]]
        
        dist = float(np.linalg.norm(gripper_pos - button_pos))
        info["button_distance_euclidienne"] = dist
        
        if "episode" not in info:
            info["episode"] = {}
        info["episode"]["button_distance_euclidienne"] = dist

        # Calcul alignement
        gripper_to_button = button_pos - gripper_pos
        norm = np.linalg.norm(gripper_to_button)
        if norm > 1e-6:
            gripper_to_button = gripper_to_button / norm
            gripper_mat = self.sim.data.site_xmat[          # pylint: disable=no-member
                self.robots[0].eef_site_id["right"]
            ].reshape(3, 3)
            gripper_forward = -gripper_mat[:, 0]
            alignment = float(np.dot(gripper_forward, gripper_to_button))
            info["alignment"] = float(np.clip(alignment, -1.0, 1.0))
        else:
            info["alignment"] = 0.0
        
        return reward, done, info
    
# Example of how to register this environment with robosuite if needed
def register_custom_env():
    """
    Register the custom environment with robosuite.
    This allows you to use robosuite.make("MyPnPCounterToCab", ...)
    """
    import robosuite
    from robosuite.environments.base import register_env
    
    register_env(MyMicrowavePressButton)