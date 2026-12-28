# 선박 탱크 드론 점검 시뮬레이션

언리얼(AirSim) 안의 8구획 선박 탱크에서 라이다 스캔, 복셀맵, 속도 기반 충돌 회피, CAD 기반 자율 점검을 실험한다.

## 실행

언리얼에서 `콘텐츠/Ship/NTNU_BallastTank` 레벨을 열고 플레이(`Alt+P`)를 누른 뒤, `airsim_env` 터미널에서 실행한다.

| 레벨 (`콘텐츠/Ship/`) | 내용 |
|---|---|
| `NTNU_BallastTank` | 원래 선박. 회피 실험(`apf_test`)은 여기서 한다 |
| `NTNU_BallastTank_Pipes` | 배관, 기둥, 가로보가 저장된 선박. 자율 점검과 스캔용 |
| `VoxelMap_Tank` | 복셀맵으로 만든 선박 |

```
cd c:\dev\ship_inspection
```

| 하고 싶은 것 | 명령 |
|---|---|
| **자율 점검 (CAD 사용)** | `python -m src.inspection.auto_inspect 1 --walls left` |
| 비행 없이 점검 계획만 보기 | `python -m src.inspection.auto_inspect 1 --plan` |
| 장애물(배관, 기둥, 가로보) 넣기 / 빼기 | `python -m src.simulator.add_obstacles` / `... --remove` |
| 속도 검증: 지도에 없는 기둥 | `python -m src.control.apf_test --obstacle` |
| 속도 검증: 격벽 (복셀맵 거리) | `python -m src.control.apf_test --map data/scans/<배관 없이 스캔한 폴더>` |
| 키보드 조종 (`--scan`은 스캔 저장) | `python -m src.control.keyboard_control --scan` |
| 8구획 자동 스캔 (`1`이면 1번만) | `python -m src.sensors.auto_scan` |
| SLAM: 라이다와 CAD로 위치 추정 (언리얼 꺼도 됨) | `python -m src.localization.icp` |
| 복셀맵 만들기 (언리얼 꺼도 됨) | `python -m src.mapping.voxel_map --show` |
| 복셀맵을 입체 그림으로 | `python -m src.mapping.voxel_view` |
| 복셀맵을 언리얼 레벨로 | `python -m src.mapping.voxel_to_unreal` |

장애물은 플레이를 멈추면 사라진다. 복셀맵에도 넣으려면 장애물을 넣은 다음 스캔한다. `apf_test`는 24개 장애물을 뺀 상태에서 실행한다.
복셀맵 프로그램은 `data/scans/`의 가장 최근 스캔을 쓴다. 다른 스캔은 폴더 경로를 뒤에 붙인다.

## 폴더

```
src/
  simulator/    드론·라이다 설정(settings), 장애물(obstacles, add_obstacles)
  sensors/      스캔 저장과 좌표 변환(scanner), 자동 스캔(auto_scan)
  mapping/      TSDF 복셀맵(voxel_map), 그림(voxel_view), 언리얼로(voxel_to_unreal), 거리 읽기(distance_map)
  localization/ 라이다 위치 추정(icp)
  planning/     CAD 점유 지도와 A*(cad), 벽 점검 경로와 점검률(sweep)
  control/      회피 식(apf), 여러 면 회피(avoid), 회피 실험(apf_test), 키보드(keyboard_control)
  inspection/   자율 점검(auto_inspect)
model/          선박 모델 원본, 언리얼 레벨을 만든 스크립트 (다시 실행할 필요 없음)
data/scans/     스캔과 복셀맵
results/        apf_test, obstacle_test, inspection
examples/       처음에 쓴 연습 코드
```

## 자율 점검이 하는 일

1. **CAD → 경로**: `model/`의 STL로 0.1 m 점유 지도를 만들고, 벽마다 1 m 앞에서 좌우로 왕복하는 경로를 만든다. 화면은 80°×60°, 겹침 20%.
2. **이동**: CAD 지도에서 A*로 길을 찾고, 통로는 한가운데로 지난다.
3. **회피**: 실시간 라이다로 주변 면을 모두 보고, 면마다 멈출 수 있는 속도까지만 낸다 (`multi`).
4. **CAD에 없는 물체**: 라이다가 찾으면 지도에 넣고 길을 다시 찾는다. 갈 수 없는 구간은 건너뛰고 기록한다.
5. **결과**: `results/inspection/<날짜_시각>/`에 `report.txt`(점검률), `path.png`, `track.csv`, `new_objects.csv`.

한계: 라이다가 못 보는 위아래는 CAD와 이미 찾은 물체로만 막는다. 위치는 시뮬레이터 참값이다. 점검률은 시야각과 가려짐으로 계산한 값이고 사진은 찍지 않는다.

## 스캔이 복셀맵이 되는 과정

1. **스캔**: 0.5 m 움직일 때마다 라이다 한 장(약 1만 점)과 그때의 라이다 위치, 자세를 저장한다.
2. **좌표 맞추기**: 센서 기준인 점을 `T = poses[i]`로 선박 좌표로 옮긴다. `p_ship = R p + t`
3. **칸 나누기**: 선박 전체를 0.1 m 정육면체로 나눈다.
4. **광선 따라가기**: 맞은 점까지 지나간 칸은 빈 공간이다. 각 칸에 표면까지의 거리를 적는다 (표면 앞 +, 뒤 -).
5. **평균**: 여러 스캔의 거리를 가중 평균한다. `D = Σ w·d / Σ w`, 가까이서 잰 값일수록 w가 크다.
6. **판정**: 라이다가 맞은 칸은 막힘, 광선이 지나가기만 한 칸은 빈 공간, 둘 다 아니면 미확인.

`src/mapping/voxel_map.py`의 `TsdfMap.integrate`(4, 5번)와 `TsdfMap.result`(6번)에 있다.

원본 Voxblox로 만들려면 Docker가 있는 PC에서 `uav_inspection`의 `docker/voxblox/run.sh <스캔 폴더> 0.1 0.1`을 실행한다.

선박 모델: [ntnu-arl/subt_cave_sim](https://github.com/ntnu-arl/subt_cave_sim) `models/bwt_8comp` (CC BY 4.0, `model/LICENSE` 참고). 언리얼용으로 형식을 바꿨다.
