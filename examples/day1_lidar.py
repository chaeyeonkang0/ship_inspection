import airsim
import numpy as np
import matplotlib.pyplot as plt
import time

client = airsim.MultirotorClient()
client.confirmConnection()

time.sleep(2)

data = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
)

if len(data.point_cloud) < 3:
    raise RuntimeError("No LiDAR points")

points = np.asarray(
    data.point_cloud,
    dtype=np.float32
).reshape(-1, 3)

distance = np.linalg.norm(points, axis=1)

print("Number of points:", len(points))
print("Nearest return:", distance.min(), "m")

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c=distance,
    s=3,
    cmap="viridis"
)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_title("NTNU Tank - AirSim LiDAR")

plt.show()
