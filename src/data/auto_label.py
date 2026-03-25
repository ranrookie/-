import csv
import shutil
from pathlib import Path

# ========= 配置 =========
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
SCORED_DIR = PROJECT_ROOT / "data" / "scored"
LABEL_DIR = PROJECT_ROOT / "data" / "labels"
OUTPUT_CSV = LABEL_DIR / "summer_scores.csv"

DIGITS = 4

SEASON_SCORE_MAP = {
    "summer": 9,
    "spring": 6,
    "autumn": 3,
    "winter": 1
}

VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp")
# =======================

SCORED_DIR.mkdir(parents=True, exist_ok=True)
LABEL_DIR.mkdir(parents=True, exist_ok=True)


def write_header_if_needed(csv_path: Path):
    if not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_name", "summer_score", "season"])


def get_scored_season_dir(season: str) -> Path:
    season_dir = SCORED_DIR / season
    season_dir.mkdir(parents=True, exist_ok=True)
    return season_dir


def get_next_index_by_season(season: str) -> int:
    season_dir = get_scored_season_dir(season)
    max_idx = 0

    for f in season_dir.iterdir():
        if not f.is_file():
            continue

        stem = f.stem
        # summer_0001
        if stem.startswith(season + "_"):
            parts = stem.split("_")
            if len(parts) == 2 and parts[1].isdigit():
                max_idx = max(max_idx, int(parts[1]))

    return max_idx + 1


def make_new_name(season: str, idx: int, suffix: str) -> str:
    return f"{season}_{idx:0{DIGITS}d}{suffix.lower()}"


def load_existing_records(csv_path: Path):
    existing = set()

    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing.add(row["image_name"])

    return existing


def list_season_images():
    items = []

    for season in SEASON_SCORE_MAP.keys():
        season_dir = RAW_DIR / season

        if not season_dir.exists():
            continue

        for p in sorted(season_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in VALID_EXTS:
                items.append((season, p))

    return items


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"找不到原始图片目录：{RAW_DIR.resolve()}")

    write_header_if_needed(OUTPUT_CSV)
    existing_records = load_existing_records(OUTPUT_CSV)
    pending = list_season_images()

    if not pending:
        print("✅ 没有待处理图片，请检查 data/raw 下的季节文件夹")
        return

    count = 0

    for season, p in pending:
        score = SEASON_SCORE_MAP[season]
        season_scored_dir = get_scored_season_dir(season)

        idx = get_next_index_by_season(season)
        new_name = make_new_name(season, idx, p.suffix)
        new_path = season_scored_dir / new_name

        while new_path.exists() or new_name in existing_records:
            idx += 1
            new_name = make_new_name(season, idx, p.suffix)
            new_path = season_scored_dir / new_name

        try:
            shutil.move(str(p), str(new_path))

            with OUTPUT_CSV.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([new_name, score, season])

            print(f"✅ {p.name} -> {season}/{new_name} | 分数={score}")

            existing_records.add(new_name)
            count += 1

        except Exception as e:
            print(f"⚠️ 处理失败：{p.name}，原因：{e}")

    print("\n🎉 自动打分完成")
    print(f"共处理图片：{count} 张")
    print(f"已打分图片目录：{SCORED_DIR.resolve()}")
    print(f"CSV文件：{OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()