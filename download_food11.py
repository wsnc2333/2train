"""从 Kaggle 下载 Food-11，整理成项目目录，并运行现有数据检查脚本。"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PROJECT_DIR = Path(__file__).resolve().parent
SPLITS = ("training", "validation", "evaluation")


def find_dataset_root(source):
    """兼容多套一层 food-11 的目录，优先使用最外层完整划分。"""
    candidates = [source] + sorted(
        {folder.parent for folder in source.rglob("training") if folder.is_dir()},
        key=lambda folder: (len(folder.parts), str(folder)),
    )
    for candidate in candidates:
        if all(any((candidate / split).glob("*.jpg")) for split in SPLITS):
            return candidate
    raise ValueError(f"没有找到包含 training/validation/evaluation JPG 图片的目录：{source}")


def validate(root):
    subprocess.run(
        [sys.executable, str(PROJECT_DIR / "check_food11.py"), str(root)], check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="使用已解压的本地目录，不访问 Kaggle")
    args = parser.parse_args()
    target = PROJECT_DIR / "data" / "food11"
    if target.exists():
        print(f"目标已存在，仅检查，不覆盖：{target}", flush=True)
        validate(target)
        return
    if args.source:
        source = args.source.expanduser().resolve()
        if not source.is_dir():
            raise ValueError(f"本地数据目录不存在：{source}")
    else:
        import kagglehub
        print("从 Kaggle 下载 vermaavi/food11（使用官方客户端缓存）。", flush=True)
        try:
            source = Path(kagglehub.dataset_download("vermaavi/food11"))
        except Exception as exc:
            raise SystemExit(
                "Kaggle 下载失败，请检查网络和数据集访问权限。需要认证时先执行：\n"
                'python -c "import kagglehub; kagglehub.login()"\n'
                "若仍是 404，可用 scp 上传此前下载的数据，再用 --source 指定解压目录。\n"
                f"原始错误：{exc}"
            ) from exc
    dataset_root = find_dataset_root(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    # 临时目录校验成功后才发布，出错时不留下看似完整的数据集。
    with tempfile.TemporaryDirectory(prefix=".food11-", dir=target.parent) as temporary:
        staging = Path(temporary) / "food11"
        staging.mkdir()
        for split in SPLITS:
            destination = staging / split
            destination.mkdir()
            # 只取一套图片，不复制重复嵌套的 food-11 目录。
            for picture in sorted((dataset_root / split).glob("*.jpg")):
                shutil.copy2(picture, destination / picture.name)
        validate(staging)
        staging.rename(target)
    print(f"数据集已就绪：{target}")


if __name__ == "__main__":
    main()
