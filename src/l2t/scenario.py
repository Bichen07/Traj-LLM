import os
import numpy as np
import matplotlib.pyplot as plt
from src.l2t.utils import read_json, L2TMap, draw_agent, COLOR_GROUP

class L2TScenario:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.load_scenario()

    def load_scenario(self):
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File {self.file_path} does not exist.")
        
        data = read_json(self.file_path)
        self.map = data.get('scenario_label').get('map')
        self.interaction = data.get('scenario_label').get('interaction')
        self.agent_nums = data.get('scenario_label').get('agent_nums')
        self.agent_behavior = data.get('agent_behavior')
        self.agent_trajectory = data.get('agent_trajectory')

        agent_names = list(self.agent_behavior.keys())
        agent_trajectory_np = {
            agent_id: [] for agent_id in agent_names
        }
        for k,v in self.agent_trajectory.items():
            for ag,pnt in v.items():
                agent_trajectory_np[ag].append((pnt['x'], pnt['y'], pnt['heading'], pnt['velocity']))
        for k,v in agent_trajectory_np.items():
            agent_trajectory_np[k] = np.array(v)
        self.agent_trajectory_np = agent_trajectory_np

    def draw(self,
             map_dir:str,
             save_path: str = None
        ):
        map_path = os.path.join(map_dir, self.map, f"{self.map}.json")
        cur_map = L2TMap(map_path)

        fig, ax = plt.subplots()
        ax.set_title(f"Map: {self.map}\nInteraction: {self.interaction}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")

        cur_map.draw(ax, linewidth=0.1)

        colors = COLOR_GROUP[::2]
        for i, (name, traj) in enumerate(self.agent_trajectory_np.items()):
            draw_agent(ax, name, traj, color=colors[i])

        ax.set_aspect("equal")
        ax.legend()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.2)
        else:
            plt.show()