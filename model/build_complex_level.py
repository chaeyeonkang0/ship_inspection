# 언리얼 에디터 안에서 실행: 복잡한 탱크 레벨 /Game/Ship/NTNU_BallastTank_Complex
# 배치는 model/complex_tank.json (python -m src.simulator.complex_tank 로 만든다). 다른 레벨은 바꾸지 않는다.
import json
import unreal

LEVEL = "/Game/Ship/NTNU_BallastTank_Complex"
items = json.load(open("C:/dev/ship_inspection/model/complex_tank.json", encoding="utf-8"))
ELL = unreal.EditorLevelLibrary
if not ELL.load_level("/Game/Ship/NTNU_BallastTank"):
    raise RuntimeError("cannot load the ship level")
load = unreal.EditorAssetLibrary.load_asset
mesh = {"pipe": load("/Game/Ship/SM_ShipPipe"), "box": load("/Engine/BasicShapes/Cube")}
steel = load("/Game/Ship/M_Voxel")
turn = {"z": unreal.Rotator(roll=0, pitch=0, yaw=0), "x": unreal.Rotator(roll=0, pitch=90, yaw=0),
        "y": unreal.Rotator(roll=90, pitch=0, yaw=0)}
for k, (n, name, shape, (x, y, z), size, axis) in enumerate(items):
    a = ELL.spawn_actor_from_object(mesh[shape], unreal.Vector(x * 100, -y * 100, z * 100), turn[axis])
    a.set_actor_scale3d(unreal.Vector(size[0], size[0], size[1]) if shape == "pipe" else unreal.Vector(*size))
    a.set_actor_label("saved_%s_c%d_%d" % (name, n, k))
    a.static_mesh_component.set_material(0, steel)
    a.static_mesh_component.set_collision_profile_name("BlockAll")
unreal.log("SHIP items {}".format(len(items)))
unreal.log("SHIP saved {}".format(unreal.EditorLoadingAndSavingUtils.save_map(ELL.get_editor_world(), LEVEL)))
unreal.log("SHIP DONE")
