# KartSim 아키텍처 및 물리/렌더링 분리 분석

> 대상 저장소: `https://github.com/kbl13350/KartSim` (`./third_party/KartSim`)  
> 분석 기준: 로컬 클론 완료 상태 (`client/` v0.1.0, `mirror/p3553` 리소스 포함, 총 537개 Rho 트랙 컨테이너 확인)

---

## 1. 로컬 하드웨어·툴체인 점검 및 백엔드 결정

| 항목 | 점검 결과 |
| --- | --- |
| OS | Windows 11 (`10.0.26300`) |
| CPU | 20 논리 코어 |
| RAM | 31.8 GB (가용 약 20.0 GB) |
| GPU | NVIDIA GeForce RTX 3060 (12,288 MiB VRAM, Driver `621.01`) |
| Python | `3.13.9` (전역 `torch 2.11.0+cpu`, `numpy 2.4.4`, `pyyaml 6.0.4`, `matplotlib 3.11.2`, `playwright` 설치; 프로젝트 전용 `.venv`에 CUDA PyTorch 및 `gymnasium`, `pytest`, `tensorboard` 구성) |
| Node.js | `v24.22.0` (`npm.cmd 11.19.1`, PowerShell 실행 정책상 `npm.ps1` 대신 `npm.cmd` 사용) |
| C++/Rust 컴파일러 | `cl`, `g++`, `clang++`, `cmake`, `rustc`, `cargo` 미설치 |

### 병렬 환경 수(`num_envs`) 및 실행 백엔드 결정
- **물리 엔진 백엔드**: KartSim의 차량 물리(`AL` 173개 메서드)와 트랙 충돌(`StaticTrackSurface`, `RouteSection`, `RouteGate`)은 `Math.fround` 기반 `float32` 연산으로 정교하게 구현되어 있으며, Node.js V8 JIT에서 DOM/WebGL 없이 직접 실행 가능하다.
- **IPC 병목 회피 전략**: 1개 환경씩 Python↔Node.js를 왕복하면 IPC 오버헤드가 크지만, **배치 바이너리 IPC 프로토콜(1 프로세스당 다수 환경 + 다중 Node.js 워커 프로세스)** 또는 **병렬 워커 풀**로 구성하면 V8 JIT 처리량을 그대로 끌어올릴 수 있다.
- **병렬 수(`num_envs`)**: 20 논리 코어 환경에서 OS·PyTorch 학습 스레드 여유를 두고 **8~16개 Node.js 워커 프로세스 × 워커당 2~8개 환경 (총 `num_envs = 16 ~ 64`)** 구성으로 5,000 SPS 이상 달성을 목표로 하며, Phase 2 벤치마크에서 실측 SPS가 5,000 SPS 미만일 경우 네이티브 확장 또는 최적화를 즉시 검토한다.

---

## 2. 물리 업데이트 루프, 고정 틱 및 입력 처리 구조

### 2.1 물리 업데이트 계층
KartSim 클라이언트의 물리 실행 파이프라인은 다음과 같은 계층으로 호출된다.

1. **브라우저 프레임 스케줄러**: [`client/src/app/frame-loop.ts`](../third_party/KartSim/client/src/app/frame-loop.ts) (`advancePresentationFrame` → `renderPresentationFrame`)
2. **타임어택 스테이지 업데이트**: [`client/src/timeattack/stage-update.ts`](../third_party/KartSim/client/src/timeattack/stage-update.ts) (`updateTimeAttackStage`)
   - AI 입력 파일 재생(`AIFrameClock`, [`client/src/timeattack/ai-input-file.ts`](../third_party/KartSim/client/src/timeattack/ai-input-file.ts)) 시 **고정 16 ms (`62.5 Hz`, `AI_TICK_MS = 16`)** 단위로 예산을 차감하며 `updateTimeAttackStage`를 스텝 실행한다.
3. **타임어택 주행 루프**: [`client/src/timeattack/driving-loop.ts`](../third_party/KartSim/client/src/timeattack/driving-loop.ts) (`updateTimeAttackDriving`)
   - `drainDrivingInput`으로 입력 이벤트를 비운 뒤 `NormalRaceCoordinator.run(effectiveNowMs, drivingSnapshot)`을 호출한다.
4. **코디네이터**: [`client/src/vehicle/normal-race-coordinator.ts`](../third_party/KartSim/client/src/vehicle/normal-race-coordinator.ts) (`NormalRaceCoordinator`)
   - `GoTrack` → `GoCourse` → `GoPlayKart` → `GoItemObstacle[]` → `GoItemEventObject[]` 순서로 틱을 조율한다.
   - `GoPlayKart.slot12`에서 `kart.update(nowMs, snapshot, track)`을 실행하고, `GoCourse.slot13`에서 `track.runOuterRoutePass(...)`로 체크포인트·구간 진행도를 갱신한다.
5. **차량 프레임 & 서브스텝 물리**:
   - 클래스 `AL`: [`client/src/generated/driving.js`](../third_party/KartSim/client/src/generated/driving.js) (필드 선언 24개 유지, 173개 전체 메서드는 `client/src/driving/*.ts`로 이관 완료)
   - 프레임 진입점: [`client/src/driving/frame-update.ts`](../third_party/KartSim/client/src/driving/frame-update.ts) (`advanceVehicleFrame`)
   - 고정 서브스텝 시계: [`client/src/vehicle/frame-clock.ts`](../third_party/KartSim/client/src/vehicle/frame-clock.ts) (`VehicleFrameClock`, 생성 모듈 별칭 `$40`)
     - 프레임 경과 시간(`elapsedMs`, 최대 500 ms 상한)을 **2 ms (`0.002 s`, 500 Hz)** 단위 슬라이스로 분할한다.
     - 즉, **표준 16 ms 틱(62.5 Hz) 1회 = 정확히 8회의 2 ms 물리 서브스텝(500 Hz)** 이 실행된다.
   - 서브스텝 파이프라인: [`client/src/driving/frame-pipeline.ts`](../third_party/KartSim/client/src/driving/frame-pipeline.ts) (`advancePhysicsSubstep`, `MAX_SUBSTEP_SECONDS = Math.fround(0.002)`)
     - 순서: 상태 타이머 → 드리프트 타이머 → 특수 노면 스캔(`MR`/`HW`) → 휠 레이캐스트(`probeWheels`) → 레일 진입 판정 → 서스펜션/종방향 추진력/조향·타이어 힘/노면 소비자/공기저항 → 속도 적분(`integrateVelocity`) → 드리프트·스피드 게이지 적산 → 트랙 벽면/장애물 OBB 충돌 해소(`resolvePrimaryCollision`, `resolveStaticObstacles`) → 휠 복구/슬립 정렬/자세 적분.
   - **결정론 특성**: 모든 핵심 벡터 연산·적분·게이지·충돌 계산에 `Math.fround()`(IEEE-754 `float32`)가 일관 적용되어 있으며, 물리 스텝 내부에 비결정적 난수(`Math.random`)나 벽시계(`Date.now`/`performance.now`) 호출이 없다.

### 2.2 입력 처리 구조
- **액션 코드 (`DrivingAction`)**: [`client/src/input/driving-input.ts`](../third_party/KartSim/client/src/input/driving-input.ts)
  - `0`: `SteerLeft` (←), `1`: `SteerRight` (→), `2`: `Forward` (↑), `3`: `Reverse` (↓)
  - `4`: `Drift` (Shift), `5`: `UseItemOrBooster` (Ctrl), `6`: `ReorderItems` (Alt), `8`: `GaugeState` (Exceed/Space), `11`: `Reset` (R)
- **엣지 누적기 (`DrivingInputAccumulator`)**:
  - 키 상태 변화(`{ action, down }`)를 `dispatch(events, report)`로 입력받아 **연속 스냅샷(`DrivingInputSnapshot`: `forward`, `reverse`, `steer`, `rawSteer`, `rawDriftHeld`, `derivedDriftHeld`)** 과 **이산 커맨드(`DrivingInputEffect`: `forward-down`, `forward-up`, `drift-start`, `drift-stop`, `use-item-or-booster`, `instant-acceleration`)** 를 동시에 생성한다.
  - 중요 세부 동작:
    - **드리프트 개시(`drift-start`)**: `Shift(Drift)`와 `Left/Right`가 동시에 눌릴 때 트리거된다(`updateDriftChord`).
    - **순간부스터(미니부스터)**: 드리프트 종료 직후 `runtime.driftLifecycleB50 = 0.5 s` 창이 열리며, 이 창 안에서 `forward-down`(↑ 뗐다가 다시 누름)이 발생해야 `physicsState = 2`로 점화된다([`client/src/driving/vehicle-commands.ts`](../third_party/KartSim/client/src/driving/vehicle-commands.ts)).
    - **수동 듀얼부스터(더블부스터)**: 일반 부스터 연소 중(`physicsState` 3 또는 4) 경과율 `dualBoosterTickMin ~ dualBoosterTickMax` 구간에서 `Ctrl`을 재입력하면 `armDualBooster()`로 예약된다. (`dualBoostAuto = true`일 때는 자동 예약, AI 랭킹 규칙은 `false`).
    - **스타트 부스터**: `GO` 시점(`|now - startAt| <= 100 ms`)에 `forward-down` 입력 시 `startRaceBooster()`(`physicsState = 1`)가 발동된다.

---

## 3. 트랙 데이터 로딩 및 기하 구조

### 3.1 아카이브 및 바이너리 포맷
- 리소스 루트: `./third_party/KartSim/mirror/`
  - 인덱스: `mirror/__p3553/archive-index` (zlib 압축 JSON, Rho 및 Rho5 컨테이너 목차)
  - 컨테이너: `mirror/p3553/track_<trackId>.rho` (537개 Rho 트랙 확인) 및 멀티파트 `.rho5`
- 디코딩 경로:
  1. [`client/src/codecs/rho.ts`](../third_party/KartSim/client/src/codecs/rho.ts) (`RhoReader`) / [`client/src/codecs/rho5.ts`](../third_party/KartSim/client/src/codecs/rho5.ts) (`Rho5Reader`)로 컨테이너 내부의 `track.1s` (및 레일 트랙의 경우 `rail.bml`) 추출.
  2. [`client/src/generated/formats.js`](../third_party/KartSim/client/src/generated/formats.js)의 `y9(Uint8Array)`가 `track.1s` 바이너리 씬 그래프를 파싱.
  3. [`client/src/resources/track-model-admission.ts`](../third_party/KartSim/client/src/resources/track-model-admission.ts)의 `extractTrackRoute(parsed, "time-attack", {})`가 충돌 삼각형(`collisionTriangles`), `RouteSection[]`, 출발 지점(`start`), 동적 장애물(`ToMovableObject`)을 추출.

### 3.2 충돌 벽면, 체크포인트, 중심선(스플라인/폴리라인)
- **정적 충돌 표면 (`StaticTrackSurface`)**: [`client/src/world/static-track-surface.ts`](../third_party/KartSim/client/src/world/static-track-surface.ts)
  - 모든 트랙 삼각형을 **4-unit (`CELL_SIZE = 4`) 2D XZ 공간 해시 격자(`cells: Map<number, number[]>`)** 에 인덱싱한다.
  - `queryBest(origin, movement, includeWalls)`:
    - `includeWalls = false`이면 `|normal.y| >= 0.65`인 주행 노면만 검사(휠 프로브·지면 스냅용).
    - `includeWalls = true`이면 측면 벽면(`|normal.y| < 0.65`) 포함 레이캐스트 가능 → RL 관측용 다방향 벽면 Raycast에 그대로 활용 가능.
  - OBB 충돌은 `triangleIntersectsOrientedBox` (`Oo`)로 차량 바운딩 박스와 교차하는 삼각형을 검출한다.
- **트랙 중심선 (`RouteSection` & `RouteFrame`)**: [`client/src/world/route.ts`](../third_party/KartSim/client/src/world/route.ts)
  - 트랙은 방향 그래프 형태의 `RouteSection[]`으로 구성되며, 각 섹션은 `{ position, forward, up }` 프레임 시퀀스(`frames`)와 `length`, 분기 간선(`outgoing`/`incoming`)을 가진다.
  - `projectSectionDistance(pos, section)`으로 차량 위치의 구간 내 전진 거리(`localDistance`)를 `float32`로 투영하고, `sampleRoute(sections, state, lookahead)`로 향후 임의 거리 전방의 중심선 좌표·접선 방향·법선을 샘플링할 수 있다.
- **체크포인트 및 랩 판정 (`RouteGate`)**: [`client/src/world/gates.ts`](../third_party/KartSim/client/src/world/gates.ts), [`client/src/world/route-state.ts`](../third_party/KartSim/client/src/world/route-state.ts)
  - 각 섹션 경계(`outgoing[].gate`)는 2개 삼각형과 법선 `normal`, 결승선 플래그 `final`로 정의된다.
  - 매 틱 `previousPosition -> currentPosition` 선분과 게이트 삼각형의 교차 방향(`+1` 정방향 / `-1` 역방향)을 판정해 섹션 전환, `completedDistance` 누적, `lap` 증가를 계산한다.

---

## 4. 렌더링·오디오 의존성과 물리 코드 결합 지점

KartSim은 이미 `src/driving/`과 `src/world/` 상당 부분이 순수 TypeScript로 분리되어 있으나, 완전 헤드리스 분리 시 반드시 절단·대체해야 하는 결합 지점이 5곳 존재한다.

| 결합 지점 | 위치 | 결합 내용 | 헤드리스 분리 방안 |
| --- | --- | --- | --- |
| **1. 변신 부스터 애니메이션 피드백 루프** | [`client/src/timeattack/stage-update.ts`](../third_party/KartSim/client/src/timeattack/stage-update.ts#L142-L147) | Three.js 모델 뷰 `kartView.update()`가 반환한 `animationSlot` (`2,4,5,6` = 변신 상태)을 다시 `physics.setAnimationSlot()`에 주입하며, `applyLongitudinalForce()`가 이를 보고 `transAccelFactor` vs `boostAccelFactor`를 선택함 | `kartView` 없이 클립 길이 테이블(`clipMs`)만으로 동일한 6상태 전이를 재현하는 순수 TS `KartAnimation` 상태 머신으로 대체 |
| **2. 씬 그룹 및 동적/장애물 행렬 소유권** | [`client/src/world/create-track-world.ts`](../third_party/KartSim/client/src/world/create-track-world.ts#L170-L200) | `createTrackWorld()`가 Three.js `Group` 객체(`makeGroup()`)와 `renderScene.clientWorldElements`를 요구함 | 더미 `group()` 팩토리를 주입하고, 정적 노면은 `StaticTrackSurface`를 직접 사용하며 동적 장애물이 있는 트랙은 순수 행렬 계산기(또는 정적 허용 트랙 우선)로 분리 |
| **3. 오디오·이펙트 원샷 래치** | [`client/src/driving/frame-update.ts`](../third_party/KartSim/client/src/driving/frame-update.ts), [`client/src/driving/vehicle-commands.ts`](../third_party/KartSim/client/src/driving/vehicle-commands.ts#L235-L250) | `collisionAudioStrength`, `landingShockAudioStrength`, `shockWaveRequest`, `trackEventEffectRequests` 등 오디오/파티클용 상태 필드를 물리 객체가 기록함 | 순수 숫자/배열 필드 기록만 수행하고 WebAudio/DOM API를 직접 호출하지 않으므로 헤드리스에서 안전하게 무시(필요 시 소비/초기화) |
| **4. 브라우저 타이머·가시성 이벤트** | [`client/src/app/frame-loop.ts`](../third_party/KartSim/client/src/app/frame-loop.ts), [`client/src/timeattack/ai-race.ts`](../third_party/KartSim/client/src/timeattack/ai-race.ts#L33-L37) | `requestAnimationFrame`, `performance.now()`, `document.hidden`, `visibilitychange` 이벤트 사용 | 헤드리스에서는 외부 시계 정수 `nowMs += dtMs` (기본 16 ms)로 직접 구동 |
| **5. 생성 모듈 간 교차 참조** | `client/src/generated/{driving,formats,vehicle,library,vendor}.js` | `driving.js`와 `formats.js`가 `three` 등 일부 유틸(`vendor.js`)을 임포트함 (`three` 자체는 순수 JS 수학/객체 포함이라 Node.js에서 임포트 가능하나 DOM/WebGL 호출 경로는 진입 금지) | `createTrackWorld`, `StaticTrackSurface`, `AL`, `NormalRaceCoordinator`, `DrivingInputAccumulator` 경로만 임포트해 DOM/Canvas/WebGL/Audio 컨텍스트를 일절 생성하지 않음 |

---

## 5. 카트라이더 테크닉 구현 현황 및 미구현/제약 요소

### 5.1 물리 엔진에 구현된 테크닉
- **드리프트 & 숏/풀 드리프트 ([`steering-tires.ts`](../third_party/KartSim/client/src/driving/steering-tires.ts), [`continuous-motion.ts`](../third_party/KartSim/client/src/driving/continuous-motion.ts))**:
  - `triggerPhase` (`driftTrigTime`, `driftTrigFactor`) → `activeDrift` → `driftDecay` 상태 전이 및 탈출 시 `driftEscapeForce` (`oneSubstepDrift`) 구현.
  - 횡속도/전진속도 비율(`|v_lat| > 1.2 * |v_fwd|`)에 따른 자동 1-서브스텝 드리프트 및 오토바이 기울기(`motorcycleType`) 구현.
- **드리프트 게이지 충전 ([`drift-gauge.ts`](../third_party/KartSim/client/src/driving/drift-gauge.ts))**:
  - 횡속도 제곱 비례(`v_right^2 * dt`)에 경과 시간별 가중치(`t < 0.2s: ×3.0`, `t < 0.5s: ×1.5`, `t >= 0.5s: ÷(2t)`)가 적용되어 **초반 짧은 드리프트(숏/톡톡이)의 게이지 효율**까지 재현됨.
  - 일반 주행 중 `committedGauge >= driftMaxGauge` 도달 시 니트로 슬롯(`speedSlots`) 자동 지급.
- **순간부스터 / 미니부스터 ([`vehicle-commands.ts`](../third_party/KartSim/client/src/driving/vehicle-commands.ts#L112-L146))**:
  - 드리프트 종료 시 0.5초 창(`driftLifecycleB50`) 내 `↑` 재입력(`forward-down`)으로 `physicsState = 2` (`driftBoostMulAccelFactor`, 기본 0.5초) 발동.
- **부스터 / 변신 부스터 / 듀얼부스터 ([`booster-state.ts`](../third_party/KartSim/client/src/driving/booster-state.ts))**:
  - 일반 부스터(`physicsState = 3`), 팀 부스터(`physicsState = 4`), 변신 가속(`transAccelFactor`), **듀얼부스터(`physicsState = 10`, `dualMulAccelFactor`)** 자동/수동 모드 모두 구현.
- **스타트 부스터 ([`vehicle-commands.ts`](../third_party/KartSim/client/src/driving/vehicle-commands.ts#L394-L403))**:
  - `GO` 전후 100 ms 창 내 `↑` 입력 시 `physicsState = 1` (`startForwardAccelSpeed`) 발동.
- **익시드(Exceed / 순간가속) & 벽 충돌 게이지 환급/보존 ([`collision-gauges.ts`](../third_party/KartSim/client/src/driving/collision-gauges.ts))**:
  - 고속 주행·부스터·벽 충돌 시 `instantGauge` 충전, `Action 8`로 `instantAccelerationActive` 발동.
  - 벽 충돌 시 미확정 드리프트 게이지 보존율(`driftGaguePreservePercent`) 및 속도 손실 기반 게이지 환급(`wallCollGauge*`) 구현.
- **특수 노면 및 3D 레일**: `dirt`/`slip`/`BH`/`MZ`/`BS`/`JM`/`DJ` 노면, `MR`/`HW` 특수 노면, `rail` 3D 궤도 물리 구현.

### 5.2 미구현 또는 헤드리스 파이프라인 제약 요소
- **드래프트(슬립스트림)**: `draftAccelerationScale` 계수는 존재하나 멀티플레이 타 차량 근접 기반이므로 1인 타임어택에서는 항상 `1.0`.
- **일부 특수 트랙 요소**: `warpnext` 순간이동 구간, 라이선스 전용 미션 포인트, 미지원 동적 노면(`deferredRoadTriangles`)이 있는 일부 트랙은 헤드리스에서 제외하고, 정적/표준 도로로 검증된 트랙(예: `village_R01` 빌리지 고가, `village_R02` 빌리지 운하 등)을 기본 대상으로 사용.
- **자동 듀얼부스터 vs AI 랭킹 수동 규칙**: 원본 웹 시뮬레이터 AI 랭킹(`ai-race.ts`)은 `dualBoostAuto = false`를 강제한다. 따라서 헤드리스와 웹 리플레이의 100% 일치를 위해 헤드리스 실행 및 리플레이 기록 시 동일한 `dualBoost` 정책(수동 키 입력 또는 `"keys"` 모드)으로 통일한다.
- **자동 복구(Reset)**: 차량 낙하(`y < -5`)·리셋 노면·2초 이상 저속 정체 시 현재 섹션의 안전한 프레임으로 복귀하는 로직을 웹 타임어택과 동일하게 유지하되, RL 학습 중에는 에피소드 조기 종료/패널티 신호로 노출한다.

---

## 6. 로컬 빌드 검증 결과

1. **의존성 설치**: `npm.cmd ci --prefix third_party/KartSim/client` → 50개 패키지 정상 설치 (4초).
2. **TypeScript 타입 체크**: `npm.cmd run typecheck --prefix third_party/KartSim/client` (`tsc --noEmit`) → **오류 0건 통과**.
3. **프로덕션 번들 빌드**: `vite build` (`client/dist/`) → **976개 모듈 정상 변환 및 번들 생성 (685 ms)**.
   - 참고: 후처리 스크립트 `tools/link-build-assets.mjs`는 Windows 비관리자 권한에서 `fs.symlink(..., "dir")` 호출 시 `EPERM`이 발생한다. 번들 자체(`client/dist/`)는 정상 완료되었으며, Phase 5 로컬 리플레이 서버에서는 심볼릭 링크 없이 `client/dist/`와 `mirror/` 정적 경로를 HTTP 서버에서 직접 마운트해 서빙한다.
