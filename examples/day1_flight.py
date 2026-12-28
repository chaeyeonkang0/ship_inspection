import airsim
import time

client = airsim.MultirotorClient()
client.confirmConnection()

name = "Drone1"

client.enableApiControl(True, vehicle_name=name)
client.armDisarm(True, vehicle_name=name)

# 현재 위치
state = client.getMultirotorState(vehicle_name=name)
p = state.kinematics_estimated.position
print("Initial position:", p)

# 현재 위치에서 0.8m 상승
client.moveToZAsync(
    p.z_val - 0.8,
    velocity=0.3,
    timeout_sec=15,
    vehicle_name=name
).join()

client.hoverAsync(vehicle_name=name).join()
time.sleep(3)

state = client.getMultirotorState(vehicle_name=name)
print("Current position:", state.kinematics_estimated.position)

collision = client.simGetCollisionInfo(vehicle_name=name)
print("Collision:", collision.has_collided)

# 착륙
client.landAsync(vehicle_name=name).join()
client.armDisarm(False, vehicle_name=name)
client.enableApiControl(False, vehicle_name=name)

print("Flight complete")
