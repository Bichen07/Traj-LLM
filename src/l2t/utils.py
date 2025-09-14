import json
import numpy as np

COLOR_GROUP = [
    '#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c',
    '#98df8a', '#d62728', '#ff9896', '#9467bd', '#c5b0d5',
    '#8c564b', '#c49c94'
]

class L2TObjectBox:
    def __init__(self, width=2, length=4, theta=0, center=(0, 0)) -> None:
        self.width = width
        self.length = length
        self.theta = theta # rad
        self.center = center
    
    def get_corners(self):
        dx = self.length / 2
        dy = self.width / 2
        corners = np.array([[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy], [-dx, -dy]])
        R = np.array([[np.cos(self.theta), np.sin(self.theta)],
                      [-np.sin(self.theta),  np.cos(self.theta)]])
        rotated_corners = np.dot(corners, R) + self.center
        return rotated_corners
    
    def draw(self, ax, color='blue', linewidth=1):
        corners = self.get_corners()
        ax.plot(corners[:, 0], corners[:, 1], color=color, linewidth=linewidth)

class L2TPedestrian(L2TObjectBox):
    def __init__(self) -> None:
        super().__init__()
        self.width = 0.3
        self.length = 0.4

class L2TBicycle(L2TObjectBox):
    def __init__(self) -> None:
        super().__init__()
        self.width = 0.8
        self.length = 2

class L2TTrafficCone(L2TObjectBox):
    def __init__(self) -> None:
        super().__init__()
        self.width = 0.4
        self.length = 0.4

class L2TVehicle(L2TObjectBox):
    def __init__(self) -> None:
        super().__init__()
        self.width = 2.0
        self.length = 4.7

def get_box(name:str) -> L2TObjectBox:
    name = name.lower()
    if 'egocar' in name:
        return L2TVehicle()
    elif 'npccar' in name:
        return L2TVehicle()
    elif 'bicycle' in name:
        return L2TBicycle()
    elif 'pedestrian' in name:
        return L2TPedestrian()
    elif 'trafficcone' in name:
        return L2TTrafficCone()
    else:
        raise ValueError(f"Unknown agent type: {name}")


def read_json(fpath:str):
    with open(fpath, 'r') as f:
        data = json.load(f)
    return data

def draw_agent(ax, name, traj_np, color='blue', linewidth=1):
    box = get_box(name)
    box.theta = traj_np[0, 2]
    box.center = traj_np[0, :2]
    box.draw(ax, color=color, linewidth=linewidth)
    ax.plot(traj_np[:, 0], traj_np[:, 1], color=color, linewidth=linewidth, label=name)

class L2TMap:
    def __init__(self, fpath:str) -> None:
        self.data = read_json(fpath)
    
    def draw(self, ax, color='gray', linewidth=1):
        for shape in self.data:
            points = np.array([[p['x'], p['y']] for p in shape['polylines']])
            if shape['map_feature_type'] == 'lane':
                ax.plot(points[:, 0], points[:, 1], color=color, linestyle="dashed", linewidth=linewidth*0.5)
            elif shape['map_feature_type'] == 'road_line':
                ax.plot(points[:, 0], points[:, 1], color=color, linewidth=linewidth)