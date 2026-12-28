# 언리얼 에디터 안에서 실행: 장애물용 원기둥 /Game/Ship/SM_ShipPipe (지름 1 m, 길이 1 m, 실제 모양으로 충돌)
import math
import unreal

OBJ = "C:/dev/ship_inspection/model/SM_ShipPipe.obj"
N = 32
ring = [(50 * math.cos(2 * math.pi * i / N), 50 * math.sin(2 * math.pi * i / N)) for i in range(N)]
with open(OBJ, "w") as f:
    f.write("o SM_ShipPipe\nvt 0 0\nvt 1 0\nvt 0 1\n")
    for z in (-50, 50):
        for x, y in ring:
            f.write("v %.4f %.4f %d\n" % (x, y, z))
    f.write("v 0 0 -50\nv 0 0 50\n")
    for i in range(N):
        a, b = i + 1, (i + 1) % N + 1
        for t in ((a, b, b + N), (a, b + N, a + N), (b, a, 2 * N + 1), (a + N, b + N, 2 * N + 2)):
            f.write("f %d/1 %d/2 %d/3\n" % t)

EAL = unreal.EditorAssetLibrary
ui = unreal.FbxImportUI()
ui.import_mesh, ui.import_as_skeletal, ui.import_materials, ui.import_textures = True, False, False, False
ui.mesh_type_to_import = unreal.FBXImportType.FBXIT_STATIC_MESH
ui.static_mesh_import_data.set_editor_property("combine_meshes", True)
ui.static_mesh_import_data.set_editor_property("auto_generate_collision", False)
task = unreal.AssetImportTask()
for k, v in dict(filename=OBJ, destination_path="/Game/Ship", automated=True, save=True, replace_existing=True, options=ui).items():
    task.set_editor_property(k, v)
unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
mesh = EAL.load_asset(task.get_editor_property("imported_object_paths")[0])
mesh.set_material(0, EAL.load_asset("/Game/Ship/M_Voxel"))
body = mesh.get_editor_property("body_setup")
body.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
body.set_editor_property("double_sided_geometry", True)
EAL.save_loaded_asset(mesh)
b = mesh.get_bounding_box()
unreal.log("SHIP pipe {} {}".format(b.min, b.max))
unreal.log("SHIP DONE")
