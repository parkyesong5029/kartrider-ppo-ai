# KartRider PPO AI (Headless KartSim End-to-End RL Pipeline)

오픈소스 로컬 웹 카트라이더 시뮬레이터([`kbl13350/KartSim`](https://github.com/kbl13350/KartSim))의 물리 엔진을 렌더링·DOM·오디오 의존성 없이 헤드리스(Headless)로 분리하고, 고속 병렬 PPO 강화학습으로 최단 기록 주행 AI를 학습한 뒤, 웹 렌더러에서 0ms 오차로 리플레이 검증하는 End-to-End 파이프라인입니다.

> **주의:** 본 프로젝트는 오직 로컬 오픈소스 시뮬레이터(`third_party/KartSim`)에서만 동작하며, 라이브 온라인 게임이나 외부 클라이언트와는 일절 연동하지 않습니다.

---

## 주요 성과 요약 (로컬 검증 완료)

| 단계 | 지표 / 검증 항목 | 실측 결과 |
| --- | --- | --- |
| **Phase 1** | KartSim 클론·분석 및 로컬 빌드 | `docs/architecture_analysis.md` 작성, `tsc --noEmit` 0오류, `vite build` 976개 모듈 685ms 완료 |
| **Phase 2** | 헤드리스 분리, 결정론 & 속도 벤치마크 | 1,000스텝 IEEE-754 비트 단위 100% 일치(`pytest tests/test_headless.py`), **단일 코어 7,635 SPS**, **12워커(96 envs) 41,725.5 SPS** (`repeat=2` 시 **50,669 physics ticks/s**) |
| **Phase 3** | Gymnasium RL 환경 & 안정성 | `check_env` (`Discrete(16)` / `MultiBinary(6)`) 통과, 랜덤 10,000스텝 NaN·메모리 누수 없음 (`pytest tests/test_env.py`) |
| **Phase 4** | 병렬 PPO 스모크 테스트 (`village_R01` 1랩) | RTX 3060 CUDA + 64 envs, **14,654 학습 SPS**, 3.49M 스텝(약 4분) 만에 랜덤 베이스라인(`진행률 5.2%, 리턴 15.6, 완주율 0%`) 대비 **공식 출발 100% 완주, 리턴 1,041.3, 최고 랩타임 70.624s (최고속도 274.2 km/h, 드리프트 42.4%, 부스터 30.6%)** 달성 |
| **Phase 5** | 폐루프 추론, ONNX & 웹 리플레이 정합성 | `checkpoints/best.onnx` 내보내기 검증, 실제 Chromium WebGL 리플레이 재생 시 **Web `70.624s` vs Headless `70.624s` (`diffMs = 0`, 최종 좌표 오차 `0.0 m`)** |

---

## 프로젝트 구조

```text
kartrider-ppo-ai/
├── third_party/KartSim/          # 원본 KartSim 저장소 (client + mirror/p3553)
├── docs/
│   ├── architecture_analysis.md  # Phase 1 물리/렌더링 구조 분석서
│   ├── benchmark_sps.json        # Phase 2 단일/멀티 프로세스 SPS 벤치마크 리포트
│   └── web_replay_preview.png    # Phase 5 Chromium WebGL 리플레이 검증 캡처
├── headless/
│   ├── node/                     # 순수 Node.js 헤드리스 물리 워커 & WallRayGrid
│   │   ├── build.mjs             # esbuild 번들러 -> headless/node/dist/*.mjs
│   │   ├── extract_kart_profile.ts
│   │   ├── ray_grid.ts           # 4-unit XZ 공간 격자 2D DDA 벽면 레이캐스터
│   │   ├── track_loader.ts       # Rho/Rho5 아카이브 직접 디코더
│   │   ├── headless_sim.ts       # KartSim AL 500Hz 서브스텝 결정론 시뮬레이터
│   │   └── worker.ts             # 고속 바이너리 stdin/stdout IPC 워커
│   ├── assets/kart_profiles.json # 추출된 카트 스펙 (0: practiceV1, 1587: zenithXUN)
│   ├── sim.py                    # HeadlessKartSim & VectorHeadlessKartSim
│   └── benchmark.py              # 단일/멀티 프로세스 SPS 측정 스크립트
├── configs/
│   ├── reward.yaml                           # 기본 보상 쉐이핑 설정
│   ├── curriculum_stage1_finish.yaml         # 1단계: 완주 우선
│   ├── curriculum_stage2_speed.yaml          # 2단계: 벽 충돌 최소화 & 기록 단축
│   └── curriculum_stage3_weak_sections.yaml  # 3단계: 취약 구간 가중 랜덤 리스폰
├── env/
│   ├── kart_env.py               # 표준 gymnasium.Env (59D 관측, Discrete(16)/MultiBinary(6))
│   └── vec_kart_env.py           # 고속 병렬 벡터 RL 환경 (커리큘럼 리스폰 & 리플레이 수집)
├── train/
│   ├── policy.py                 # MLP / Frame Stacking / LSTM Actor-Critic + RunningObsNormalizer
│   └── train_ppo.py              # CleanRL 스타일 병렬 PPO 학습기 (TensorBoard/CSV/플롯/자동 저장)
├── eval/
│   └── evaluate.py               # 폐루프 추론 평가기 & ONNX 내보내기
├── tools/
│   ├── replay_format.py          # KartSim 표준 kart-ai-live-trajectory-v1 직렬화/역직렬화
│   ├── web_replay_app.ts         # Three.js WebGL + KartSim 물리 브라우저 리플레이 엔진
│   ├── build_web_replay.mjs      # 브라우저 번들러 -> tools/web_replay_dist/replay_app.js
│   ├── replay_page.html          # 실시간 키 HUD/계기판/정합성 표시 웹 UI
│   └── replay_in_web.py          # 로컬 HTTP 리플레이 서버 & Playwright 자동 정합성 검증기
├── checkpoints/                  # best.pt, latest.pt, best.onnx
├── replays/                      # best_lap.json (KartSim 표준 16ms 엣지 포맷)
├── runs/                         # TensorBoard 로그, metrics.csv, training_curve.png
└── tests/
    ├── test_headless.py          # 1,000스텝 비트 단위 결정론 & 레이캐스트 테스트
    ├── test_env.py               # Gymnasium check_env & 10,000스텝 메모리/NaN 테스트
    └── test_replay_parity.py     # 리플레이 재시뮬레이션 0ms 일치 & ONNX 유효성 테스트
```

---

## 빠른 실행 가이드 (Windows PowerShell)

### 1. 초기 빌드 (클론·의존성 설치 후 최초 1회)
```powershell
# KartSim 클라이언트 의존성 설치 및 빌드
npm.cmd ci --prefix third_party/KartSim/client
npm.cmd run typecheck --prefix third_party/KartSim/client

# 헤드리스 물리 워커 & 브라우저 리플레이 앱 번들 빌드 + 카트 프로필 추출
node headless/node/build.mjs
node headless/node/dist/extract_kart_profile.mjs 0 1587
node tools/build_web_replay.mjs
```

### 2. 전체 자동화 테스트 및 SPS 벤치마크
```powershell
# Phase 2, 3, 5 통합 테스트 실행
.venv\Scripts\python.exe -m pytest tests/ -v

# 단일 코어 및 멀티 프로세스 SPS 벤치마크
.venv\Scripts\python.exe -m headless.benchmark --track village_R01
```

### 3. 고속 병렬 PPO 학습 (커리큘럼 1 → 2 → 3단계)
```powershell
# 1단계: 완주 우선 (기본 스모크/초기 학습)
.venv\Scripts\python.exe -m train.train_ppo `
  --track village_R01 --laps 1 --kart-id 0 `
  --num-workers 8 --envs-per-worker 8 --num-steps 256 `
  --total-timesteps 3500000 --action-repeat 2 --frame-stack 2 `
  --reward-config configs/curriculum_stage1_finish.yaml `
  --exp-name ppo_village_R01_stage1

# 2단계: 1단계 모델 이어서 벽 충돌 최소화 & 기록 단축
.venv\Scripts\python.exe -m train.train_ppo `
  --track village_R01 --laps 1 --kart-id 0 `
  --resume checkpoints/best.pt `
  --total-timesteps 5000000 `
  --reward-config configs/curriculum_stage2_speed.yaml `
  --exp-name ppo_village_R01_stage2

# 3단계: 취약 구간 집중 랜덤 리스폰 미세조정 (LSTM 옵션 사용 시 --use-lstm 추가)
.venv\Scripts\python.exe -m train.train_ppo `
  --track village_R01 --laps 1 --kart-id 0 `
  --resume checkpoints/best.pt `
  --total-timesteps 5000000 `
  --reward-config configs/curriculum_stage3_weak_sections.yaml `
  --exp-name ppo_village_R01_stage3
```
- TensorBoard 확인: `.venv\Scripts\tensorboard.exe --logdir runs`
- 최고 기록 갱신 시 `checkpoints/best.pt`와 `replays/best_lap.json`이 자동 저장됩니다.

### 4. 폐루프 평가, ONNX 내보내기 및 웹 리플레이 검증
```powershell
# 학습된 모델 폐루프 평가 + ONNX 내보내기 + 리플레이 저장
.venv\Scripts\python.exe -m eval.evaluate `
  --checkpoint checkpoints/best.pt `
  --export-onnx checkpoints/best.onnx `
  --save-replay replays/best_lap.json

# Chromium WebGL 자동 정합성 검증 (헤드리스 기록 vs 웹 렌더러 기록 0ms 오차 확인)
python -m tools.replay_in_web `
  --replay replays/best_lap.json `
  --verify --screenshot docs/web_replay_preview.png

# 브라우저에서 직접 3D 주행 리플레이 감상 (http://127.0.0.1:8785/replay.html)
python -m tools.replay_in_web --replay replays/best_lap.json --port 8785
```
