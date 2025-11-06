"""
TrackEval 便利啟動腳本。

用法（範例）：

python run_trackeval.py \
    --trackeval-path /path/to/TrackEval \
    --gt-root ../data/raw/MOT17/train \
    --trackers builtin simple

此指令會呼叫 TrackEval 的 run_mot_challenge.py，並將結果輸出到 stats/trackeval。
"""

import argparse
from pathlib import Path

import trackeval  # type: ignore


def main():
    parser = argparse.ArgumentParser(
        description="呼叫 TrackEval 評估 MOT17 追蹤結果",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--gt-root",
        default="../data/raw/MOT17/train",
        help="MOT17 ground truth 目錄（train 或 test）",
    )
    parser.add_argument(
        "--trackers-folder",
        default="trackers",
        help="追蹤結果根目錄，需符合 TrackEval 的資料夾結構",
    )
    parser.add_argument(
        "--output-folder",
        default="stats/trackeval",
        help="TrackEval 輸出的統計資料夾",
    )
    parser.add_argument(
        "--trackers",
        nargs="*",
        default=None,
        help="要評估的追蹤器名稱（資料夾名稱）；若省略則評估全部",
    )
    parser.add_argument(
        "--tracker-sub-folder",
        default="data",
        help="TrackEval 期待的子資料夾名稱（預設 data，可改成 res 等）",
    )
    parser.add_argument(
        "--benchmark",
        default="MOT17",
        help="TrackEval benchmark 名稱（例如 MOT17、MOT20）",
    )
    parser.add_argument(
        "--seqmap-file",
        default=None,
        help="自訂 seqmap 路徑（例如 TrackEval/data/seqmaps/mot_challenge/MOT17-train.txt）",
    )
    parser.add_argument(
        "--seqmap-folder",
        default=None,
        help="提供 seqmap 目錄，TrackEval 會自動尋找對應檔案",
    )
    parser.add_argument(
        "--sequences",
        nargs="*",
        default=None,
        help="直接指定要評估的序列（例：MOT17-02-DPM）；會讀取對應 seqinfo.ini",
    )
    args = parser.parse_args()

    trackers_root = Path(args.trackers_folder).resolve()
    output_dir = Path(args.output_folder).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_config = trackeval.Evaluator.get_default_eval_config()
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    metrics_config = {'METRICS': ['HOTA', 'CLEAR', 'Identity'], 'THRESHOLD': 0.5}

    dataset_config['GT_FOLDER'] = str(Path(args.gt_root).resolve())
    dataset_config['TRACKERS_FOLDER'] = str(trackers_root)
    dataset_config['OUTPUT_FOLDER'] = str(output_dir)
    dataset_config['BENCHMARK'] = args.benchmark
    dataset_config['TRACKER_SUB_FOLDER'] = args.tracker_sub_folder
    dataset_config['SKIP_SPLIT_FOL'] = True
    if args.trackers:
        dataset_config['TRACKERS_TO_EVAL'] = list(args.trackers)
    if args.seqmap_file:
        dataset_config['SEQMAP_FILE'] = str(Path(args.seqmap_file).resolve())
    if args.seqmap_folder:
        dataset_config['SEQMAP_FOLDER'] = str(Path(args.seqmap_folder).resolve())
    if args.sequences:
        dataset_config['SEQ_INFO'] = {seq: None for seq in args.sequences}

    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)

    metrics_list = []
    for metric_cls in [trackeval.metrics.HOTA, trackeval.metrics.CLEAR, trackeval.metrics.Identity]:
        metrics_list.append(metric_cls(metrics_config))

    evaluator.evaluate([dataset], metrics_list)


if __name__ == "__main__":
    main()
