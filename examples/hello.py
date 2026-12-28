import airsim

c = airsim.MultirotorClient()
c.confirmConnection()          # 언리얼과 연결
c.enableApiControl(True)       # Python이 조종권을 가짐
c.armDisarm(True)              # 모터 켜기

print("이륙")
c.takeoffAsync().join()

print("앞으로 5 m, 높이 2 m")
c.moveToPositionAsync(5, 0, -2, 1).join()   # x, y, z, 속도(m/s)

p = c.getMultirotorState().kinematics_estimated.position
print("도착 위치:", round(p.x_val, 2), round(p.y_val, 2), round(p.z_val, 2))

print("착륙")
c.landAsync().join()
c.armDisarm(False)
c.enableApiControl(False)