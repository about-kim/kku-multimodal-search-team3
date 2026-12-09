# 5주차 최종 시연: 필요한 산출물이 없으면 만들고 데모 서버를 켭니다.
#   powershell -ExecutionPolicy Bypass -File .\run_demo.ps1            # 없는 것만 만들고 서버 실행
#   powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -Retrain   # 모델을 다시 학습하고 서버 실행
#   powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -Alpha 0   # 인기 섞기 없이 (4주차 리허설과 같은 서버)
param([switch]$Retrain, [int]$Port = 8000, [string]$Alpha = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "data\processed\train.parquet")) {
    if (-not (Test-Path "data\raw\articles.csv")) { python tools\make_toy_data.py; if (-not $?) { exit 1 } }
    python -m common.split; if (-not $?) { exit 1 }
}
if (-not (Test-Path "artifacts\recs_pop_test.parquet")) {
    python -m common.baseline --split test; if (-not $?) { exit 1 }
    python -m common.baseline --split val; if (-not $?) { exit 1 }
}
if (-not (Test-Path "artifacts\item_emb.parquet")) { python -m search.clip_embed; if (-not $?) { exit 1 } }
if (-not (Test-Path "artifacts\faiss\img_flat.index")) { python -m search.faiss_index --build; if (-not $?) { exit 1 } }
if (-not (Test-Path "artifacts\onboarding_items.parquet")) { python -m search.onboarding; if (-not $?) { exit 1 } }   # 시드 45, 60개
foreach ($v in "A", "B") {
    if ($Retrain -or -not (Test-Path "artifacts\tt${v}_test.pt")) {
        python -m ranking.two_tower --variant $v --split test; if (-not $?) { exit 1 }   # 학습 10회, 온도 0.1, 번호 가림 0.5
    }
}
if ($Alpha -ne "") { $env:KKU_POP_ALPHA = $Alpha }   # 서버 실사용 추천의 인기 섞기 비율 (기본 0.5)

Write-Host ""
Write-Host "서버 시작: http://localhost:$Port/test (실사용 화면) · http://localhost:$Port/ (시연 화면) · http://localhost:$Port/docs"
Write-Host "끄려면 Ctrl+C"
python -m uvicorn experiment.server:app --port $Port
