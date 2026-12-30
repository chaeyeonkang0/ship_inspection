# 따라 하기: 스캔부터 복셀맵, 학습, 비행까지

직접 스캔해서 복셀맵을 만들고, AirSim 안에서 정책을 학습시키고, 그 정책으로 나는 과정이다. 명령은 모두 **명령 프롬프트(cmd)** 기준이고, 프로젝트가 `C:\dev\ship_inspection`에 있다고 본다.

## 전체 흐름

> 이 문서는 **지금 실행되는 코드**를 따라 하는 순서다. 복셀맵을 먼저 만든 다음 난다. 앞으로는 CAD로 점검할 곳을 정하고 날면서 복셀맵을 만드는 순서로 바꾼다 ([새 전체 흐름](../README.md#전체-흐름)).

```mermaid
flowchart TD
    SCAN["① 스캔 비행<br>라이다와 고도 센서 기록"] --> SLAM["② SLAM<br>드론이 있던 위치 계산"]
    SLAM --> MAP["③ 복셀맵<br>0.1 m 칸: 막힘 / 빈 공간 / 미확인"]
    MAP --> SPOT["④ 자리 뽑기<br>복셀 표면에서 1 m 떨어진 곳"]
    SPOT -->|"출발점과 목표점"| TRAIN["⑤ AirSim에서 학습<br>TD3, 참조 행동 a* = 속도를 넣은 포텐셜"]
    TRAIN --> POLICY["학습한 정책"]
    SPOT -->|"멈출 자리"| FLY["⑥ 점검 비행<br>정책으로 날아가 표면 1 m 앞에서 정지"]
    POLICY --> FLY
    LIDAR["비행 중 라이다"] -.->|"장애물까지 거리"| TRAIN
    LIDAR -.-> FLY
```

**복셀맵을 만들고, 그 복셀맵에서 뽑은 자리로 학습하고, 학습한 정책으로 그 자리까지 날아가 멈춘다.**

| | 무엇을 정하나 | 무엇을 보나 |
|---|---|---|
| 복셀맵 | **어디로 갈지**: 복셀 표면에서 1 m인 자리 | 스캔 비행의 기록 |
| 학습한 정책 | **어떻게 갈지**: 장애물을 피하며 그 자리까지 | 비행하는 순간의 라이다, 드론의 속도 |

정책에 복셀맵을 통째로 넣지는 않는다. 지도에 없는 물체도 라이다로 보고 피하게 하고, 탱크 하나의 모양을 외우지 않게 하기 위해서다.

지금 되는 것 (2026-12-30)

| 단계 | 하는 일 | 언리얼 | 걸리는 시간 | 상태 |
|---|---|---|---|---|
| [0](#0-준비) | 준비 | 켬 | | |
| [1](#1-직접-조종하기) | 키보드로 조종하며 센서 확인 | 플레이 | | 확인함 |
| [2](#2-연습-1번-구획만-스캔해서-복셀맵-만들기) | 1번 구획만 스캔해서 복셀맵 | 플레이 | 약 3분 | 확인함 |
| [3](#3-본-작업-slam으로-전체-복셀맵-만들기) | 전체 스캔 → SLAM → 복셀맵, 메시 | 스캔할 때만 | 스캔 약 10분 + 계산 약 35분 | 확인함 |
| [4](#4-복셀맵을-언리얼에서-보기) | 복셀맵을 언리얼 레벨로 | 닫음 | 몇 분 | 배관 탱크 지도로 확인함 |
| [5](#5-복셀맵에서-뽑은-자리로-학습하기) | AirSim에서 학습 | 플레이 | 1,000번에 3~6시간 (추정) | **코드만 확인. 성적이 오르는지는 확인 전** |
| [6](#6-복셀-표면-1-m-앞에서-멈추기) | 복셀 표면 1 m 앞에서 정지 | 플레이 | 10곳에 약 3분 | 1번 구획에서 한 번 확인. 10곳 중 9곳 정지 |

처음이면 0 → 1 → 2를 해 보고 3으로 넘어간다.

## 0. 준비

1. `C:\dev\AirSim\Unreal\Environments\Blocks\Blocks.uproject`를 더블클릭해 언리얼을 연다.
2. 콘텐츠 브라우저의 `콘텐츠/Ship/`에서 **`NTNU_BallastTank_Complex`** 를 연다. 배관, 사다리, 발판 등 242개가 들어 있는 탱크다.
3. 명령 프롬프트를 열고 가상환경을 켠다. 줄 앞에 `(airsim_env)`가 보이면 된다.
   ```
   C:\dev\airsim_env\Scripts\activate.bat
   cd C:\dev\ship_inspection
   ```
4. 센서 설정을 저장한다. 처음 한 번, 그리고 `src/simulator/settings.py`를 바꿨을 때만 한다.
   ```
   python -m src.simulator.settings
   ```
5. 언리얼에서 **플레이**(`Alt+P`)를 누른다. 설정은 플레이를 누를 때 읽으므로 4번을 먼저 한다.

**드론을 움직이는 프로그램은 한 번에 하나만 실행한다.** 조종, 스캔, 학습을 같이 켜면 서로 다른 명령을 보낸다.

## 1. 직접 조종하기

```
python -m src.control.keyboard_control
```

언리얼 화면을 한 번 클릭한 뒤 조종한다.

| 키 | 동작 | 키 | 화면 |
|---|---|---|---|
| `W` `S` `A` `D` | 앞, 뒤, 왼쪽, 오른쪽 | `L` | 라이다 점 켜고 끄기 |
| `Q` `E` | 왼쪽, 오른쪽으로 회전 | `0` | 카메라 창 3개 켜고 끄기 |
| `Space` `C` | 위, 아래 | `1` `2` `3` | 앞 카메라 깊이, 아래 카메라, 앞 카메라 |
| `Shift` | 빠르게 (1.0 m/s) | `B` `F` | 뒤에서 보기, 드론 시점 |
| `X` | 착륙하고 종료 | | |

다음 단계로 가기 전에 `L`과 `0`으로 라이다 점과 카메라 창을 끈다. 켜 두면 느려진다.

## 2. 연습: 1번 구획만 스캔해서 복셀맵 만들기

여기서는 시뮬레이터가 알려 주는 **정답 위치**를 쓴다. 빠르게 과정을 익히는 용도다.

1. 플레이 상태에서 스캔한다. 드론이 정해진 길을 스스로 난다.
   ```
   python -m src.sensors.auto_scan 1
   ```
   직접 조종하면서 모으려면 `python -m src.control.keyboard_control --scan`을 쓰고 `X`로 끝낸다.
2. 복셀맵과 입체 그림을 만든다. 언리얼은 꺼도 된다. 폴더를 적지 않으면 가장 최근 스캔을 쓴다.
   ```
   python -m src.mapping.voxel_map
   python -m src.mapping.voxel_view
   ```

`data\scans\<날짜_시각>\`에 생기는 것:

| 파일 | 내용 |
|---|---|
| `frames.npz` | 라이다 스캔과 그때의 위치 |
| `tsdf_map.npz` | 복셀맵. 0.1 m 칸마다 표면까지의 거리와 막힘 / 빈 공간 / 미확인 |
| `tsdf_map.png`, `voxel_view.png` | 지도 그림, 입체 그림 |
| `occupied.ply` | 막힌 칸 |

## 3. 본 작업: SLAM으로 전체 복셀맵 만들기

정답 위치 대신 **라이다와 아래쪽 고도용 카메라로 구한 위치**로 지도를 만들고, 정답은 출발 자세와 오차 채점에만 쓴다. 지금은 라이다를 설계도(CAD)에 맞추는 방식이고, 설계도 없이 추정하는 LiODOM으로 바꾸는 중이다 ([아래](#고도와-liodom-오차-재기)).

1. 플레이 상태에서 8개 구획을 촘촘히 기록한다. 라이다는 초당 최대 10장이고, 고도용 카메라를 함께 읽어서 컴퓨터에 따라 4~8장으로 줄 수 있다.
   ```
   python -m src.sensors.auto_scan --dense
   ```
   이 비행 자체는 정답 위치를 보고 난다. SLAM 계산은 비행이 끝난 뒤에 한다.
2. 위치를 구하고 복셀맵과 메시를 만든다. 언리얼은 꺼도 된다.
   ```
   python -m src.mapping.slam_map
   ```
3. 메시를 다듬는다. 처음 한 번은 `pip install --no-deps --target data/mesh_lib pymeshlab`이 필요하다.
   ```
   python -m src.mapping.refine_mesh
   ```

결과는 `results\voxel_map\<날짜_시각>\`에 있다.

| 확인할 것 | 어디서 | 2026-12-29에 얻은 값 |
|---|---|---|
| SLAM 위치 오차 | `report.md` 첫 줄 | RMSE 2.9 cm, 최대 21.1 cm |
| 찾은 물체 | `report.md` 표 | 242개 중 242개 |
| 잘못 생긴 복셀 | `report.md` 마지막 줄 | 0.64% |
| 메시와 실제 표면의 거리 | `mesh.md` | 평균 5.1 cm |

메시(`data\scans\<날짜_시각>\mesh_refined.ply`)는 MeshLab 같은 프로그램으로 연다.

- 채점은 `NTNU_BallastTank_Complex`를 8개 구획 모두 스캔했다고 보고 한다. 다른 레벨에서 기록했으면 2번과 3번에 `--plain`을 붙인다.
- 위치 오차가 크게 나오면(예: 최대 0.3 m 넘음) 그 지도는 쓰지 말고 다시 기록한다.

### 라이다와 카메라 2대를 합친 지도

앞(`Front`)과 아래(`Down`) 카메라의 깊이를 라이다 지도에 더한다. 라이다가 위아래 15도만 봐서 놓친 면이 채워진다. 드론은 사방을 보려고 천천히 돌면서 난다.

```
python -m src.sensors.auto_scan 1 --dense --depth
python -m src.mapping.fuse_depth
```

첫 줄은 플레이 상태에서 약 2분, 둘째 줄은 언리얼을 꺼도 된다. 결과는 `results\fusion\<날짜_시각>\`에 있다.

| 1번 구획 (2026-12-29, 1회) | 구조물 안쪽 면이 나타난 비율 | 물체 표면이 나타난 비율 |
|---|---|---|
| 라이다만 | 92.7% | 97.1% |
| 라이다 + 카메라 2대 | 98.2% | 99.0% |

라이다와 카메라를 한 창에서 보려면 드론이 바닥에 있을 때 `python -m src.sensors.camera_viewer`를 실행한다 (`S` 저장, `Q` 끝내기). 기록할 때는 끈다.

### 고도와 LiODOM 오차 재기

위에서 `--dense --depth`로 기록했으면 언리얼 없이 바로 잴 수 있다. 폴더를 적지 않으면 가장 최근 기록을 쓴다.

```
python -m src.localization.height_check
python -m src.localization.liodom
```

| 명령 | 재는 것 | 결과 | 4번 구획에서 얻은 값 (2026-12-30) |
|---|---|---|---|
| `height_check` | 아래 깊이 카메라 + IMU로 구한 고도 | `results\fusion\<날짜_시각>\height.md` | RMSE 2.9 cm, 최대 12 cm |
| `liodom` | 설계도 없이 구한 위치 | `results\liodom\<날짜_시각>\report.md` | RMSE 16 cm, 최대 22 cm |

표의 마지막 줄(`+ 고도 + IMU`)이 지금 쓰는 방법이다. 다른 구획을 기록하려면 `auto_scan 1`의 숫자를 바꾼다.

### 두 논문과 비교

| | 지도를 만드는 때 | 갈 곳을 정하는 방법 | 비행 중 장애물 거리 |
|---|---|---|---|
| MUSSOL-3D | 비행이 끝난 뒤 (Voxblox) | 임무(벽 훑기 등)마다 지점을 계산하고 PID로 난다. 사람이 감독한다 | 그 순간의 라이다 |
| Cooperative UAVs | 비행 중 SLAM으로 위치와 지도 | 경로 지점들을 GAT가 드론에 나누고, TD3 정책이 그 지점까지 난다 | 그 순간의 라이다와 깊이 카메라 |
| **이 프로젝트** | 스캔 비행이 끝난 뒤 (MUSSOL-3D 방식) | **복셀 표면에서 1 m인 자리를 뽑고**, TD3 정책이 거기까지 난다 | 그 순간의 라이다 |

두 논문 모두 복셀 표면에서 거리를 재어 멈추지는 않는다. 다만 복셀맵에서 볼 거리를 정해 점검 위치를 뽑는 방법은 이미 있다 ([NTNU, 2023](https://arxiv.org/abs/2311.03838)). 이 프로젝트에서 새로 보려는 것은 속도를 포텐셜 안에 넣은 참조 행동과, 학습한 정책으로 그 자리까지 나는 부분이다.

## 4. 복셀맵을 언리얼에서 보기

복셀로 된 탱크를 레벨 `VoxelMap_Tank`로 만든다. **언리얼을 닫고** 실행한다. 에디터가 하나 더 켜지므로 같이 열어 두면 메모리가 모자랄 수 있다.

```
python -m src.mapping.voxel_to_unreal data/scans/<날짜_시각>
```

작은 언리얼 창이 떴다가 저절로 닫힌다. `완성`이 나오면 언리얼을 열고 `콘텐츠/Ship/VoxelMap_Tank`를 연다. 있던 `VoxelMap_Tank`는 새 지도로 바뀐다. 폴더를 적지 않으면 가장 최근 지도를 쓴다.

이 레벨은 보기용이다. 스캔과 학습은 `NTNU_BallastTank_Complex`에서 한다.

## 5. 복셀맵에서 뽑은 자리로 학습하기

드론이 AirSim 안에서 실제로 날면서 배운다. 출발점과 목표점은 3단계의 복셀맵에서 뽑은, **표면에서 1 m 떨어진 자리**다(구획마다 80곳). 8개 구획이 모두 있는 지도가 필요하고, 적지 않으면 그런 지도 가운데 가장 최근 것을 쓴다.

1. `NTNU_BallastTank_Complex`를 열고 플레이를 누른다. `L`과 카메라 창은 끈다.
2. 언리얼의 `편집 > 에디터 개인설정`에서 `Use Less CPU when in Background`를 검색해 **끈다**. 켜져 있으면 다른 창을 볼 때 언리얼이 느려져 드론이 엉뚱하게 난다. 한 번만 하면 된다.
3. 먼저 40번만 날려 본다. `python`이 아니라 PyTorch가 있는 `data\rl_env`의 파이썬으로 실행한다.
   ```
   set PYTHONPATH=C:\dev\AirSim\PythonClient;C:\dev\airsim_env\Lib\site-packages
   data\rl_env\Scripts\python.exe -m src.learning.air_train --episodes 40 --name test
   ```
4. 충돌이 계속 늘지 않으면 본 학습을 한다. `Ctrl+C`로 멈췄다가 같은 명령을 다시 실행하면 마지막 저장(50번마다)부터 이어서 한다.
   ```
   data\rl_env\Scripts\python.exe -m src.learning.air_train --episodes 1000
   ```

10번 날 때마다 한 줄씩 나온다.

| 화면의 값 | 뜻 | 좋은 방향 |
|---|---|---|
| 도착, 충돌 | 최근 50번 가운데 횟수 | 도착은 늘고 충돌은 준다 |
| 보상 | 참조 행동 `a*`와 비슷하게 난 정도. 최고 1 | 1에 가까워진다 |
| 갱신 | 신경망을 고친 횟수 | 계속 늘어야 한다. 0이면 배우고 있지 않은 것 |
| 채점 | 학습에 쓰지 않은 1번 구획의 20곳. 100번마다, 가장 좋은 정책을 따로 저장 | 도착이 20에 가까워진다 |

무엇을 배우나

| 항목 | 내용 |
|---|---|
| 시작 | 전에 2D에서 학습한 `td3_potential_1`. 여기에 상하 움직임을 더한다 |
| 관측 | 라이다 거리 36방향, 목표 방향과 거리, **드론 속도**, 위아래 빈 거리, 직전 행동 |
| 행동 | 전진, 회전, 상하 속도 (최고 1.0 m/s, 상하 0.3 m/s) |
| 보상 | `1 − Σ(a − a*)²`, 도착 +2, 충돌 −2 (Cooperative UAVs와 같음) |
| `a*` | 속도를 넣은 포텐셜 ([식](autonomy.md#속도를-넣은-포텐셜)) |
| 처음 30번 | 준비 단계. 정책은 상하 움직임만 배우고, 점수를 예측하는 신경망을 먼저 키운다 |
| 언제 배우나 | 한 번 날고 나면 제자리에 멈춰서 배운다 |

결과: 기록은 `results\learning_air\td3_follow.json`, 채점한 경로 그림은 같은 이름의 `.png`, 신경망은 `data\learning_air\`. 다시 채점만 하려면 끝에 `--test`를 붙인다. 처음부터 새로 하려면 `--name`을 다른 이름으로 준다.

## 6. 복셀 표면 1 m 앞에서 멈추기

자리만 먼저 뽑아 본다. 언리얼이 없어도 된다.
```
python -m src.inspection.voxel_stop --plan
```
`results\voxel_stop\plan_comp1.png`에서 초록 점이 멈출 자리, 화살표가 바라볼 표면이다.

플레이 상태에서 난다.
```
python -m src.inspection.voxel_stop
```

언리얼 화면을 클릭하고 `B`를 누르면 드론을 따라가며 볼 수 있다. 초록 점과 번호는 멈출 자리, 노란 화살표는 거기서 표면까지 1 m, 노란 큰 점은 지금 가는 자리, 하늘색 선은 지나온 길이다.

1. 학습한 정책이 라이다를 보며 자리 근처까지 난다. **지금은 2D에서 학습한 정책을 쓰고, 5단계에서 새로 학습한 정책은 아직 연결하지 않았다.** 높이는 규칙으로 맞춘다.
2. 0.4 m 안에 들어오면 정해진 규칙으로 표면을 바라보고, 복셀 표면까지 1 m에 맞춰 2초 머문다. 학습이 하는 부분이 아니다.
3. 머무는 동안의 거리를 복셀 표면과 실제 표면에서 따로 재서 `results\voxel_stop\`에 저장한다.

2026-12-29에 1번 구획 10곳을 한 번 난 결과 (안전장치 켬, 위치와 속도는 시뮬레이터 참값):

| 항목 | 값 |
|---|---|
| 정지 / 충돌 / 시간 초과 | 9 / 0 / 1 |
| 멈춘 동안 복셀 표면까지 | 평균 0.96 m (0.93~0.99) |
| 멈춘 동안 실제 표면까지 | 평균 1.00 m (0.95~1.06) |

![정지 비행](../results/voxel_stop/td3_potential_1_comp1.png)

2번 자리는 약 0.4 m 앞에서 더 다가가지 못해 시간이 끝났다. 거리는 드론 중심에서 잰 것이다.

이동할 때는 안전장치가 켜져 있다. 끄려면 `--no-safe`를 붙인다.

## 7. 미리 정한 지점을 스스로 돌기

설계도(CAD)로 길을 찾고, 학습한 정책으로 지점들을 차례로 들른다. 설계도에 없는 물체는 라이다로 찾아 돌아간다.

1. `model\points.csv`에 지점을 적는다. 이름, x, y, z이고 x는 앞, y는 왼쪽, z는 바닥에서의 높이(m)다. 1번 구획 가운데가 x = 0.1이고 구획 간격은 10.1이다.
2. 길을 확인한다. 언리얼이 없어도 된다. 그림은 `results\visit_points\plan\path.png`에 생긴다.
   ```
   python -m src.inspection.visit_points --plan
   ```
3. `NTNU_BallastTank_Complex`에서 플레이를 누르고 난다. `--near`를 붙이면 가까운 지점부터 간다.
   ```
   python -m src.inspection.visit_points
   ```

2026-12-30에 1~2번 구획의 10곳을 돈 결과: 10곳 모두 도착, 충돌 0, 123초, 가장 가까웠던 거리 0.73 m. 폭 1.45 m인 통로는 정해진 규칙으로 지나고, 정책이 두 번 막힌 길도 규칙이 대신 난다(49 m 중 4 m). 위치는 시뮬레이터 참값이다.

## 8. 드론 2대로 나누어 돌기

1. 드론 2대 설정을 저장하고, 언리얼에서 플레이를 다시 누른다. Drone2는 Drone1의 오른쪽 2 m에서 출발한다. 1대로 돌아가려면 `--drones 2` 없이 실행한다.
   ```
   python -m src.simulator.settings --drones 2
   ```
2. 지점을 나눈다. 언리얼이 없어도 되지만 PyTorch가 필요해서 다른 가상환경으로 실행한다. 학습한 신경망(`data\allocation\gat.pt`)은 저장소에 없으므로, 없으면 `--train`으로 먼저 학습한다(40분).
   ```
   data\rl_env\Scripts\python.exe -m src.allocation.gat
   data\rl_env\Scripts\python.exe -m src.allocation.gat --points model\points_all.csv
   ```
   드론별 순서와 그림은 `results\allocation\points\`와 `results\allocation\points_all\`에 생긴다.
3. 함께 난다. 위는 1~2번 구획 10곳(약 100초), 아래는 전체 선박 32곳(약 6분)이다.
   ```
   python -m src.inspection.two_drones
   python -m src.inspection.two_drones --drone1 results\allocation\points_all\drone1.csv --drone2 results\allocation\points_all\drone2.csv
   ```

   날고 있는 두 드론을 전체 선박 지도에서 보려면 명령 프롬프트를 하나 더 열어 실행한다. 보기만 하고 드론에 명령은 보내지 않는다.
   ```
   python -m src.inspection.live_map results\allocation\points_all\drone1.csv results\allocation\points_all\drone2.csv
   ```

지나온 길은 Drone1이 파란색, Drone2가 주황색이다. 결과는 `results\two_drones\<날짜_시각>\`의 `report.md`와 `path.png`다.

## 안 될 때

| 증상 | 해결 |
|---|---|
| `Connected` 뒤에 멈춤 | 플레이를 눌렀는지, 일시정지가 아닌지 확인 |
| 키를 눌러도 드론이 안 움직임 | 언리얼 화면을 한 번 클릭 |
| `맵이 아닙니다` | `NTNU_BallastTank`로 시작하는 레벨을 열고 플레이 |
| 드론이 이상하게 움직임 | 다른 프로그램이 드론을 움직이고 있는지 확인. 중지 → 플레이 → 다시 실행 |
| 아래 카메라가 안 보임 | `python -m src.simulator.settings` 실행 후 중지 → 플레이 |
| 언리얼이 멈춤 | 메모리가 모자랄 수 있다. 라이다 점과 카메라 창을 같이 켜지 않고, 안 쓰는 프로그램을 닫는다 |
| `구획 ...을 모두 스캔한 복셀맵이 없습니다` | 3단계로 전체 지도를 먼저 만든다 |
| `No module named airsim` | 0단계의 `activate.bat`부터. 5단계라면 `set PYTHONPATH=...` 줄부터 |
| `No module named torch` | 5단계는 `python`이 아니라 `data\rl_env\Scripts\python.exe`로 실행 |
| `No module named src` | `cd C:\dev\ship_inspection`부터 |

`data\` 폴더는 용량이 커서 GitHub에 없다. 다른 PC에서는 AirSim, 레벨, `data\rl_env`(PyTorch)를 따로 준비해야 한다.

## 명령 모음

**비행 (플레이 상태에서)**

| 하고 싶은 것 | 명령 |
|---|---|
| 자율 점검 | `python -m src.inspection.auto_inspect 1 --walls left` |
| SLAM 위치로 자율 점검 | `python -m src.inspection.auto_inspect 1 --walls left --slam` |
| 회피 실험: 지도에 없는 기둥 | `python -m src.control.apf_test --obstacle` |
| 회피 실험: 격벽 | `python -m src.control.apf_test --map data/scans/<배관 없이 스캔한 폴더>` |
| 키보드 조종 (`--scan`은 스캔 저장) | `python -m src.control.keyboard_control --scan` |
| 미리 정한 지점 방문 (`model/points.csv`) | `python -m src.inspection.visit_points` |
| 복셀 표면 1 m 앞에서 멈추기 | `python -m src.inspection.voxel_stop` |
| 복셀맵용 자동 스캔 (`1`을 붙이면 1번 구획만) | `python -m src.sensors.auto_scan` |
| SLAM용 촘촘한 기록 | `python -m src.sensors.auto_scan --dense` |
| 라이다와 카메라 깊이를 함께 기록 | `python -m src.sensors.auto_scan 1 --dense --depth` |
| 라이다와 카메라 2대를 합친 지도 | `python -m src.mapping.fuse_depth` |
| 라이다와 카메라를 한 창에서 보기 | `python -m src.sensors.camera_viewer` |
| 원래 선박에 배관 임시로 넣기 / 빼기 | `python -m src.simulator.add_obstacles` / `--remove` |

**계산 (언리얼 없이)**

| 하고 싶은 것 | 명령 |
|---|---|
| 지점을 드론 2대에 나누기 (GAT) | `python -m src.allocation.gat` |
| GAT 학습 / 채점 | `python -m src.allocation.gat --train` / `--test` |
| 작업 분배 비교 기준 (벽 32개) | `python -m src.allocation.tasks` |
| 점검 계획 그림 | `python -m src.inspection.auto_inspect 1 --plan` |
| 고도 오차 재기 (`--dense --depth` 기록) | `python -m src.localization.height_check data/slam/<폴더>` |
| SLAM 오차 재기 (CAD 정합) | `python -m src.localization.icp data/slam/<폴더>` |
| LiODOM 오차 재기 (CAD 없이) | `python -m src.localization.liodom data/slam/<폴더>` |
| 복셀맵 만들기 | `python -m src.mapping.voxel_map --show` |
| 복셀맵 입체 그림 | `python -m src.mapping.voxel_view` |
| 복셀맵을 언리얼 레벨로 | `python -m src.mapping.voxel_to_unreal` |

**학습 (언리얼 없이, PyTorch가 있는 `data\rl_env` 사용)**

| 하고 싶은 것 | 명령 |
|---|---|
| 전부 학습 (멈춰도 다시 실행하면 이어서) | `data\rl_env\Scripts\python.exe -m src.learning.train --hours 12 --seeds 10` |
| 목표에 가까워지면 점수를 주는 보상으로 학습 | `data\rl_env\Scripts\python.exe -m src.learning.train --progress --hours 12 --seeds 10` |
| `potential`을 포함한 `a*` 4가지 학습 | `data\rl_env\Scripts\python.exe -m src.learning.train --slow --hours 12 --seeds 10` |
| 신경망을 AirSim에서 쓸 수 있게 변환 | `data\rl_env\Scripts\python.exe -m src.learning.train export --progress` |
| 학습한 정책으로 AirSim 비행 (플레이 상태에서, airsim_env) | `python -m src.learning.fly td3_velocity_0 --safe` |
| 지금까지의 결과표와 그림 (`--progress`나 `--slow`를 붙이면 그 학습) | `data\rl_env\Scripts\python.exe -m src.learning.train report` |
| 학습 없이 참조 행동만 비교 | `python -m src.learning.tank_env` |

결과는 `results/learning/`에 저장된다. `data/`는 GitHub에 없으므로 다른 PC에서는 가상환경을 만들고 `torch`, `numpy`, `matplotlib`을 설치한다.

- 폴더를 적지 않으면 가장 최근 것을 쓴다. 복셀맵은 `data/scans/`, SLAM은 `data/slam/`에서 찾는다.
- 라이다와 고도 센서 설정을 바꾸면 `python -m src.simulator.settings`를 실행하고 플레이를 다시 누른다.
- 다른 PC에서는 AirSim을 설치하고 `model/`의 스크립트로 레벨을 다시 만들어야 한다. 경로는 `C:\dev\ship_inspection`을 기준으로 적혀 있다.
