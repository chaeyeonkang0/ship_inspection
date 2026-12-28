# 언리얼 에디터 안에서 실행: 배관, 기둥, 가로보를 저장한 레벨 /Game/Ship/NTNU_BallastTank_Pipes
# 배치는 src/simulator/add_obstacles.py의 LAYOUT을 그대로 쓴다. 원래 레벨은 바꾸지 않는다.
import ast
import unreal

SOURCE = "C:/dev/ship_inspection/src/simulator/add_obstacles.py"
LEVEL = "/Game/Ship/NTNU_BallastTank_Pipes"
tree = ast.parse(open(SOURCE, encoding="utf-8").read())
layout = next(ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and n.targets[0].id == "LAYOUT")
ELL = unreal.EditorLevelLibrary
if not ELL.load_level("/Game/Ship/NTNU_BallastTank"):
    raise RuntimeError("cannot load the ship level")
mesh = unreal.EditorAssetLibrary.load_asset("/Game/Ship/SM_ShipPipe")
turn = {"z": unreal.Rotator(roll=0, pitch=0, yaw=0), "x": unreal.Rotator(roll=0, pitch=90, yaw=0),
        "y": unreal.Rotator(roll=90, pitch=0, yaw=0)}
for n in range(8):
    for name, (x, y, z), d, length, axis in layout:
        at = unreal.Vector((0.1 + 10.1 * n + x) * 100, -y * 100, z * 100)
        a = ELL.spawn_actor_from_object(mesh, at, turn[axis])
        a.set_actor_scale3d(unreal.Vector(d, d, length))
        a.set_actor_label("saved_%s_c%d" % (name, n + 1))
        a.static_mesh_component.set_collision_profile_name("BlockAll")
unreal.log("SHIP saved {}".format(unreal.EditorLoadingAndSavingUtils.save_map(ELL.get_editor_world(), LEVEL)))
unreal.log("SHIP DONE")
