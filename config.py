"""프로젝트 공통 설정 — 세 팀이 모두 이 파일 하나만 봅니다.

데이터셋이 바뀌면 이 파일의 '원본 데이터' 부분만 고칩니다.
기본값은 Kaggle H&M Personalized Fashion Recommendations 형식입니다.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ── 원본 데이터 ───────────────────────────────────────────────
RAW_DIR = ROOT / "data" / "raw"
TX_FILE = "transactions_train.csv"      # 구매 로그
ITEM_FILE = "articles.csv"              # 상품 정보
IMAGE_DIR = RAW_DIR / "images"          # 상품 이미지 폴더

# 원본 컬럼 이름 → 프로젝트 공통 이름
TX_COLS = {"t_dat": "ts", "customer_id": "user_id", "article_id": "item_id", "price": "price"}
ITEM_ID_COL = "article_id"
ITEM_TEXT_COLS = ["prod_name", "product_type_name", "colour_group_name", "detail_desc"]
ITEM_CATEGORY_COL = "product_group_name"


def image_path(item_id: str) -> Path:
    """H&M 이미지 규칙: images/010/0108775015.jpg (앞 3자리 폴더)."""
    return IMAGE_DIR / item_id[:3] / f"{item_id}.jpg"


# ── 분할 규칙 (split.py가 사용, 바꾸면 SPLIT_VERSION을 올리고 공지) ──
SPLIT_VERSION = "v1"
SEED = 42
LAST_WEEKS = 12          # 원본에서 최근 N주만 사용 (Colab 메모리 보호)
SAMPLE_USERS = 20_000    # 사용자 표본 수 (None이면 전체)
VAL_DAYS = 7             # 학습 기간 뒤 1주 = 검증
TEST_DAYS = 7            # 마지막 1주 = 테스트

# ── 공통 산출물 경로 ─────────────────────────────────────────
PROC_DIR = ROOT / "data" / "processed"   # split.py 결과 (각자 실행해 생성)
ART_DIR = ROOT / "artifacts"             # 팀별 결과물 (임베딩, 추천 결과 등)
ITEMS = PROC_DIR / "items.parquet"
TRAIN = PROC_DIR / "train.parquet"
VAL = PROC_DIR / "val.parquet"
TEST = PROC_DIR / "test.parquet"
ITEM_EMB = ART_DIR / "item_emb.parquet"  # 검색팀 → 추천팀

# ── 평가 ────────────────────────────────────────────────────
K = 12                   # 최종 추천 개수
CANDIDATES = 200         # Two-Tower 후보 개수
EMB_DIM = 512            # CLIP ViT-B/32 임베딩 차원

# ── 5주차 최종 조합 (팀 합의 · 멘토 전체 데이터 검증) ─────────────
# 추천팀 4주차: 학습 10회, 온도 0.10, 번호 가림 0.5 (ranking/two_tower.py 기본값)
TT_EPOCHS = 10
TT_TEMP = 0.1
TT_ID_DROP = 0.5
# 인기 섞기: 섞은 점수 = 모델 점수(표준화) + POP_ALPHA × 인기 점수(log(1+판매 수) 표준화)
#   alpha 0.5는 추천팀 4주차 팀 값(권구현·오영민 합의). 멘토 전체 데이터(S0·S1·S2)에서도 모든 단계·시드에서 recall이 올랐음.
#   시연 서버에 적용한 것은 5주차 통합 때의 선택입니다(4주차 유지연 리허설은 섞기 없는 alpha 0 서버).
#   대가: 서로 다른 상품 수·흰색 일치가 줄어듦(권구현·홍연일 4주차). 끄려면 환경변수 KKU_POP_ALPHA=0
POP_ALPHA = float(os.environ.get("KKU_POP_ALPHA", "0.5"))
POP_DAYS = 7             # 0이면 학습 기간 전체 판매 수
# 검색팀 4주차(김대한): 첫 화면 대표 상품 시드 (artifacts/onboarding_items.parquet)
ONBOARDING_SEED = 45
ONBOARDING_N = 60
