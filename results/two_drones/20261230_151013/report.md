드론 2대로 지점 32개 중 **31개 도착**, 전체 387초 (계산한 예상 278초)

- 두 드론 중심 사이가 가장 가까웠던 거리: 2.00 m (드론 폭 1.0 m. 착륙하러 내려가기 직전까지)
- 비행: td3_potential_1 + 안전장치. 서로 피하기: potential. 통로는 규칙. 위치와 속도는 시뮬레이터 참값

| 드론 | 도착 | 걸린 시간 | 예상 | 통로 기다림 | 물체와 가장 가까웠던 거리 | 난 거리 (정책 / 규칙) | 중단 |
|---|---|---|---|---|---|---|---|
| Drone1 | 14/14 | 365초 | 261초 | 0초 | 0.72 m | 99 / 23 m | 없음 |
| Drone2 | 17/18 | 387초 | 278초 | 11초 | 0.72 m | 96 / 25 m | 없음 |

| 드론 | 순서 | 지점 | 결과 | 시간 | 머문 동안 지점과의 거리 |
|---|---|---|---|---|---|
| Drone1 | 1 | 1-left | 도착 | 10초 | 19 cm |
| Drone1 | 2 | 2-left-high | 도착 | 33초 | 9 cm |
| Drone1 | 3 | 2-right | 도착 | 19초 | 25 cm |
| Drone1 | 4 | 3-left-high | 도착 | 38초 | 9 cm |
| Drone1 | 5 | 4-left-high | 도착 | 33초 | 9 cm |
| Drone1 | 6 | 5-left-high | 도착 | 33초 | 14 cm |
| Drone1 | 7 | 6-left-high | 도착 | 33초 | 10 cm |
| Drone1 | 8 | 7-right | 도착 | 33초 | 28 cm |
| Drone1 | 9 | 7-right-low | 도착 | 11초 | 12 cm |
| Drone1 | 10 | 8-left-high | 도착 | 39초 | 15 cm |
| Drone1 | 11 | 8-right | 도착 | 14초 | 5 cm |
| Drone1 | 12 | 8-right-low | 도착 | 11초 | 13 cm |
| Drone1 | 13 | 8-left | 도착 | 14초 | 15 cm |
| Drone1 | 14 | 7-left-high | 도착 | 45초 | 10 cm |
| Drone2 | 1 | 1-right-low | 도착 | 9초 | 13 cm |
| Drone2 | 2 | 1-right | 도착 | 11초 | 12 cm |
| Drone2 | 3 | 1-left-high | 도착 | 14초 | 19 cm |
| Drone2 | 4 | 2-left | 도착 | 34초 | 14 cm |
| Drone2 | 5 | 2-right-low | 도착 | 14초 | 12 cm |
| Drone2 | 6 | 3-left | 도착 | 50초 | 12 cm |
| Drone2 | 7 | 3-right | 도착 | 15초 | 12 cm |
| Drone2 | 8 | 3-right-low | 도착 | 11초 | 11 cm |
| Drone2 | 9 | 4-left | 도착 | 44초 | 14 cm |
| Drone2 | 10 | 4-right | 도착 | 14초 | 12 cm |
| Drone2 | 11 | 4-right-low | 도착 | 11초 | 11 cm |
| Drone2 | 12 | 5-right | 도착 | 38초 | 28 cm |
| Drone2 | 13 | 5-right-low | 도착 | 11초 | 13 cm |
| Drone2 | 14 | 5-left | 도착 | 13초 | 19 cm |
| Drone2 | 15 | 6-right | 도착 | 33초 | 25 cm |
| Drone2 | 16 | 6-right-low | 도착 | 11초 | 12 cm |
| Drone2 | 17 | 6-left | 도착 | 15초 | 15 cm |
| Drone2 | 18 | 7-left | 길 없음 | 38초 |  |
