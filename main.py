#!/usr/bin/env python3
"""
YOLO 追蹤器主要入口。

用法：
    python main.py --track --video path/to/video.mp4
    python main.py --evaluate --dataset data/MOT17
"""

import argparse
from pathlib import Path
import yaml
import time
from typing import Dict

from src.detection.detector import YOLODetector
from src.tracking.factory import create_tracker
from src.evaluation.evaluator import MOTEvaluator
from src.utils.video import VideoReader, VideoWriter
from src.utils.visualization import create_visualization
from src.utils.io import save_results


def load_config(config_path: str) -> Dict:
    """從 YAML 檔載入組態。"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def run_tracking(config: Dict, video_path: str = None, output_path: str = None):
    """
    在影片上執行物件偵測與追蹤。

    Args:
        config: 組態字典
        video_path: 影片路徑（指令列優先）
        output_path: 輸出影片路徑（指令列優先）
    """
    # 指令列參數覆寫組態
    if video_path:
        config['video']['input_path'] = video_path
    if output_path:
        config['video']['output_path'] = output_path

    input_video = config['video']['input_path']
    if not input_video:
        raise ValueError("未指定輸入影片，請使用 --video 或設定 video.input_path。")

    print(f"開始處理影片：{input_video}")

    # 初始化偵測器與追蹤器
    print("初始化偵測器與追蹤器...")
    detection_cfg = config['detection']
    detector = YOLODetector(
        model_path=detection_cfg['model_path'],
        conf_threshold=detection_cfg.get('conf_threshold', 0.25),
        iou_threshold=detection_cfg.get('iou_threshold', 0.45),
        device=detection_cfg.get('device', 'cpu'),
        classes=detection_cfg.get('classes')
    )
    tracker = create_tracker(config['tracking'])

    # 開啟影片來源
    with VideoReader(input_video) as reader:
        print(f"影片資訊：{reader.get_info()}")

        # 需要時建立影片輸出
        writer = None
        if config['video']['save_video']:
            output_fps = config['video'].get('fps') or reader.fps
            writer = VideoWriter(
                output_path=config['video']['output_path'],
                fps=output_fps,
                frame_size=(reader.width, reader.height)
            )

        # 逐影格處理
        frame_results = {}
        frame_count = 0
        start_time = time.time()

        for frame in reader:
            frame_count += 1

            detections = detector.detect(frame)

            # 更新追蹤器
            tracks = tracker.update(detections)

            # 紀錄軌跡結果
            frame_results[frame_count] = tracks

            # 視覺化輸出
            if config['video']['save_video'] or config['video']['display']:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0

                vis_frame = create_visualization(
                    frame,
                    detections=detections if config['visualization']['show_detections'] else None,
                    tracks=tracks if config['visualization']['show_tracks'] else None,
                    fps=fps,
                    frame_id=frame_count
                )

                if writer:
                    writer.write(vis_frame)

                # TODO: 支援即時視窗顯示
                # if config['video']['display']:
                #     cv2.imshow('Tracking', vis_frame)
                #     if cv2.waitKey(1) & 0xFF == ord('q'):
                #         break

            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                print(f"已處理 {frame_count}/{reader.frame_count} 影格（{fps:.1f} FPS）")

        # 清理資源
        if writer:
            writer.release()

        # 儲存結果
        results_dir = Path(config['output']['results_dir'])
        results_dir.mkdir(parents=True, exist_ok=True)

        save_format = config['output']['save_format']
        results_filename = config['output'].get('results_filename')

        if not results_filename:
            results_filename = _default_results_filename(input_video, save_format)

        results_file = results_dir / results_filename
        save_results(frame_results, results_file, format=save_format)

        elapsed = time.time() - start_time
        print("\n處理完成！")
        print(f"總耗時：{elapsed:.2f}s")
        print(f"平均 FPS：{frame_count / elapsed:.1f}")
        print(f"結果檔案：{results_file}")


def run_evaluation(config: Dict, dataset_path: str = None, results_path: str = None):
    """
    在 MOT17 集上評估追蹤結果。

    Args:
        config: 組態字典
        dataset_path: MOT17 路徑（指令列優先）
        results_path: 追蹤結果路徑（指令列優先）
    """
    if dataset_path:
        config['evaluation']['dataset_root'] = dataset_path

    print(f"開始在 MOT17 評估：{config['evaluation']['dataset_root']}")

    # 建立評估器
    evaluator = MOTEvaluator(
        gt_path=Path(config['evaluation']['dataset_root']) / config['evaluation']['split'],
        pred_path=results_path or Path(config['output']['results_dir']),
        iou_threshold=config['evaluation']['iou_threshold']
    )

    # 執行評估
    sequences = config['evaluation'].get('sequences') or None
    results = evaluator.evaluate_dataset(sequences)

    # 印出指標
    print("\n" + "=" * 80)
    print("評估結果")
    print("=" * 80)

    for seq_name, metrics in results.items():
        print(f"\n{seq_name}:")
        print(f"  MOTA: {metrics['MOTA']:.2f}%")
        print(f"  MOTP: {metrics['MOTP']:.2f}%")
        print(f"  IDF1: {metrics['IDF1']:.2f}%")
        print(f"  Precision: {metrics['Precision']:.2f}%")
        print(f"  Recall: {metrics['Recall']:.2f}%")
        print(f"  FP: {metrics['FP']}, FN: {metrics['FN']}, IDs: {metrics['IDs']}")

    # 儲存評估結果
    if config['output']['save_metrics']:
        metrics_file = Path(config['output']['results_dir']) / "metrics.json"
        evaluator.export_results(results, metrics_file)


def main():
    parser = argparse.ArgumentParser(description="YOLO Multi-Object Tracker")

    # Mode selection
    parser.add_argument('--evaluate', action='store_true', help='Run evaluation mode')
    parser.add_argument('--track', action='store_true', help='Run tracking mode')

    # Tracking arguments
    parser.add_argument('--video', type=str, help='Input video path')
    parser.add_argument('--output', type=str, help='Output video path')

    # 評估相關參數
    parser.add_argument('--dataset', type=str, help='MOT17 資料集路徑')
    parser.add_argument('--results', type=str, help='追蹤結果路徑')

    # 組態檔路徑
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                        help='組態檔路徑')

    args = parser.parse_args()

    # 載入組態
    config = load_config(args.config)

    # 依模式執行
    if args.evaluate:
        run_evaluation(config, args.dataset, args.results)
    elif args.track or args.video:
        run_tracking(config, args.video, args.output)
    else:
        parser.print_help()
        print("\n請指定 --track 或 --evaluate 模式")


def _default_results_filename(input_video: str, save_format: str) -> str:
    """
    依據影片來源推導出合理的預設結果檔名。

    Args:
        input_video: 使用者提供的影片路徑（檔案或影像序列）
        save_format: 輸出格式 ('mot', 'json', 'csv')

    Returns:
        不含路徑的檔名字串
    """
    extension = {
        'mot': 'txt',
        'json': 'json',
        'csv': 'csv'
    }.get(save_format, save_format)

    path = Path(input_video)
    path_str = str(path)

    # 影像序列模式（例如 .../img1/%06d.jpg）
    if "%" in path_str:
        candidates = [
            path.parent.parent.name,  # 例如 MOT17-02-DPM
            path.parent.name,         # 例如 img1
            path.stem                 # 例如 %06d
        ]
        for candidate in candidates:
            if candidate and "%" not in candidate:
                return f"{candidate}.{extension}"
        return f"results.{extension}"

    # 一般影片檔
    stem = path.stem or "results"
    return f"{stem}.{extension}"


if __name__ == '__main__':
    main()
