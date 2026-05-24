import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def create_parallelepiped(sx, sy, sz):
    return np.array([
        [-sx,-sy,-sz,1], [sx,-sy,-sz,1], [sx,sy,-sz,1], [-sx,sy,-sz,1],
        [-sx,-sy,sz,1], [sx,-sy,sz,1], [sx,sy,sz,1], [-sx,sy,sz,1]
    ]).T

def get_rotation_matrix(a):
    rx = np.array([[1,0,0,0], [0,np.cos(a),-np.sin(a),0], [0,np.sin(a),np.cos(a),0], [0,0,0,1]])
    ry = np.array([[np.cos(a),0,np.sin(a),0], [0,1,0,0], [-np.sin(a),0,np.cos(a),0], [0,0,0,1]])
    return ry @ rx

CONFIG_3D = {
    'dims': (2.5, 1.5, 1.5),
    'speed': 3.0,
    'grid_limit': 10
}

edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
faces_idx = [[0,1,2,3], [4,5,6,7], [0,1,5,4], [2,3,7,6], [0,3,7,4], [1,2,6,5]]

fig, ax = plt.subplots(figsize=(7, 7))
ax.set_xlim(-CONFIG_3D['grid_limit'], CONFIG_3D['grid_limit'])
ax.set_ylim(-CONFIG_3D['grid_limit'], CONFIG_3D['grid_limit'])
ax.set_aspect('equal')
ax.grid(True)

vertices = create_parallelepiped(*CONFIG_3D['dims'])
lines = [ax.plot([], [], '-', lw=2)[0] for _ in edges]
faces = [plt.Polygon(np.zeros((4,2))) for _ in faces_idx]
for face in faces: ax.add_patch(face)

def update(frame, cfg, v_data):
    angle = np.radians(frame * cfg['speed'])
    proj = get_rotation_matrix(angle) @ v_data
    
    fade = (np.sin(angle) + 1) / 2
    active_color = (fade, 0.2, 1 - fade)
    
    for idx, (s, e) in enumerate(edges):
        lines[idx].set_data([proj[0,s], proj[0,e]], [proj[1,s], proj[1,e]])
        lines[idx].set_color(active_color)
        lines[idx].set_alpha(fade)
    
    for idx, f_pts in enumerate(faces_idx):
        faces[idx].set_xy(proj[:2, f_pts].T)
        faces[idx].set_facecolor(active_color)
        faces[idx].set_alpha(fade * 0.6)
        
    return lines + faces

ani = FuncAnimation(fig, update, frames=360, interval=30, blit=True,
                    fargs=(CONFIG_3D, vertices))
plt.show()