"""固定模型，在验证集比较 232/240/256 短边缩放 × 是否水平翻转 TTA。"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

if __package__:
    from . import analyze
else:
    import analyze

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if not args.checkpoint.is_file() or args.batch_size < 1 or args.num_workers < 0:
        parser.error("请检查 checkpoint、batch-size 和 num-workers")
    checkpoint = args.checkpoint.expanduser().resolve()
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    output = PROJECT_ROOT / "reports" / f"inference_sweep_{checkpoint.parent.name}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for resize in (232, 240, 256):
        for tta in (False, True):
            print(f"\nInference experiment {len(rows)+1}/6: resize={resize}, hflip_tta={tta}", flush=True)
            argv = ["--checkpoint", str(checkpoint), "--resize-size", str(resize),
                    "--device", args.device, "--batch-size", str(args.batch_size),
                    "--num-workers", str(args.num_workers)]
            if tta:
                argv.append("--hflip-tta")
            # 所有候选只运行 validation，不查询 evaluation，也不生成测试提交。
            result = analyze.main(split="validation", argv=argv)
            metrics = result["metrics"]
            rows.append({"resize_size": resize, "hflip_tta": tta,
                         **{key: metrics[key] for key in ("samples", "accuracy", "loss", "macro_f1")},
                         "report_dir": result["report_dir"]})
            analyze.write_csv(output / "comparison.csv", list(rows[0]), rows)
    baseline = next(r for r in rows if r["resize_size"] == 256 and not r["hflip_tta"])
    # 准确率相同则优先单次推理，再比较验证损失；不拿测试集挑方案。
    best = max(rows, key=lambda r: (r["accuracy"], not r["hflip_tta"], -r["loss"]))
    summary = {"checkpoint": str(checkpoint), "split": "validation", "results": rows,
               "baseline": baseline, "selected": best,
               "selection_rule": "highest validation accuracy; ties: no TTA, then lower loss"}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nResize  HFlip-TTA   Val accuracy   Delta vs 256-single   Macro F1")
    for row in rows:
        print(f"{row['resize_size']:6d}  {str(row['hflip_tta']):9s}  {row['accuracy']:12.2%}"
              f"  {(row['accuracy']-baseline['accuracy'])*100:+19.2f} pp  {row['macro_f1']:.4f}")
    print(f"Selected: resize={best['resize_size']}, hflip_tta={best['hflip_tta']}")
    print(f"Summary: {output}")


if __name__ == "__main__":
    main()
