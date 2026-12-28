# 언리얼 에디터 안에서 실행되는 스크립트: 모델을 가져와 /Game/Ship/NTNU_BallastTank 레벨을 만든다
# (환경 변수를 주면 다른 모델로 만든다. voxel_to_unreal.py가 이렇게 사용한다)
import os
import unreal

DIR = "/Game/Ship"
LEVEL = DIR + "/" + os.environ.get("SHIP_LEVEL", "NTNU_BallastTank")
OBJ = os.environ.get("SHIP_OBJ", "C:/dev/ship_inspection/model/SM_NTNU_BallastTank.obj")
MATERIAL = os.environ.get("SHIP_MATERIAL", "M_ShipSteel")
COLOR = [float(v) for v in os.environ.get("SHIP_COLOR", "0.35,0.22,0.16").split(",")]
EAL, ELL = unreal.EditorAssetLibrary, unreal.EditorLevelLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()

# 레벨이 이미 있으면 SHIP_REPLACE일 때만, 레벨은 두고 그 안의 모델만 새로 바꾼다
exists = EAL.does_asset_exist(LEVEL)
if exists and not os.environ.get("SHIP_REPLACE"):
    raise RuntimeError("level already exists: " + LEVEL)

# 메시 가져오기
ui = unreal.FbxImportUI()
ui.import_mesh, ui.import_as_skeletal = True, False
ui.import_materials = ui.import_textures = False
ui.mesh_type_to_import = unreal.FBXImportType.FBXIT_STATIC_MESH
d = ui.static_mesh_import_data
d.set_editor_property("combine_meshes", True)
d.set_editor_property("auto_generate_collision", False)
d.set_editor_property("generate_lightmap_u_vs", False)
task = unreal.AssetImportTask()
for k, v in dict(filename=OBJ, destination_path=DIR, automated=True, save=True,
                 replace_existing=True, options=ui).items():
    task.set_editor_property(k, v)
tools.import_asset_tasks([task])
paths = task.get_editor_property("imported_object_paths")
mesh = EAL.load_asset(paths[0])

# 강판 재질 (양면)
if EAL.does_asset_exist(DIR + "/" + MATERIAL):
    mat = EAL.load_asset(DIR + "/" + MATERIAL)
else:
    mat = tools.create_asset(MATERIAL, DIR, unreal.Material, unreal.MaterialFactoryNew())
    mat.set_editor_property("two_sided", True)
    MEL = unreal.MaterialEditingLibrary
    color = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -400, 0)
    color.set_editor_property("constant", unreal.LinearColor(COLOR[0], COLOR[1], COLOR[2], 1))
    MEL.connect_material_property(color, "", unreal.MaterialProperty.MP_BASE_COLOR)
    rough = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant, -400, 200)
    rough.set_editor_property("r", 0.8)
    MEL.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
    MEL.recompile_material(mat)
mesh.set_material(0, mat)

# 실제 삼각형 형상으로 충돌: 격벽 통로가 막히지 않는다
body = mesh.get_editor_property("body_setup")
body.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
body.set_editor_property("double_sided_geometry", True)
if not (EAL.save_loaded_asset(mat) and EAL.save_loaded_asset(mesh)):
    raise RuntimeError("cannot save the model")
box = mesh.get_bounding_box()
unreal.log("SHIP bounds cm {} {}".format(box.min, box.max))

# 레벨
if not exists:
    if not ELL.new_level(LEVEL):
        raise RuntimeError("new_level failed")
    V, R = unreal.Vector, unreal.Rotator
    ship = ELL.spawn_actor_from_object(mesh, V(0, 0, 0), R(0, 0, 0))
    ship.set_actor_label("NTNU_BallastTank")     # 스캔/실험 프로그램이 이 이름으로 선박을 찾는다
    ship.static_mesh_component.set_collision_profile_name("BlockAll")
    start = ELL.spawn_actor_from_class(unreal.PlayerStart, V(0, 0, 100), R(0, 0, 0))
    for i in range(8):                       # 구획마다 조명 하나
        lamp = ELL.spawn_actor_from_class(unreal.PointLight, V(10 + 1010 * i, 0, 850), R(0, 0, 0))
        lamp.set_actor_label("TankLight_%d" % (i + 1))
        c = lamp.point_light_component
        c.set_mobility(unreal.ComponentMobility.MOVABLE)
        c.set_editor_property("intensity_units", unreal.LightUnits.LUMENS)
        c.set_intensity(12000)
        c.set_attenuation_radius(1500)
        c.set_cast_shadows(False)            # 내장 그래픽 부하를 줄인다
    ws = ELL.get_editor_world().get_world_settings()
    ws.set_editor_property("default_game_mode", unreal.load_class(None, "/Script/AirSim.AirSimGameMode"))
    ws.set_editor_property("force_no_precomputed_lighting", True)
    unreal.log("SHIP saved {}".format(ELL.save_current_level()))
unreal.log("SHIP DONE")
