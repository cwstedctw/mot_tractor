#!/usr/bin/env python3
"""
Main entry point for YOLO tracker.

Usage:
    python main.py --video path/to/video.mp4
    python main.py --evaluate --dataset data/MOT17
"""

import argparse
from pathlib import Path
import yaml
import time
from typing import Dict

from src.detection.detector import YOLODetector
from src.tracking.tracker import MultiObjectTracker
from src.evaluation.evaluator import MOTEvaluator
from src.utils.video import VideoReader, VideoWriter
from src.utils.visualization import create_visualization
from src.utils.io import save_results


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def run_tracking(config: Dict, video_path: str = None, output_path: str = None):
    """
    Run object detection and tracking on video.

    Args:
        config: Configuration dictionary
        video_path: Path to input video (overrides config)
        output_path: Path to output video (overrides config)
    """
    # Override config with command-line arguments
    if video_path:
        config['video']['input_path'] = video_path
    if output_path:
        config['video']['output_path'] = output_path

    input_video = config['video']['input_path']
    if not input_video:
        raise ValueError("No input video specified")

    print(f"Processing video: {input_video}")

    # Initialize detector and tracker
    print("Initializing detector and tracker...")
    # TODO: Implement actual detector initialization
    # detector = YOLODetector(
    #     model_path=config['detection']['model_path'],
    #     conf_threshold=config['detection']['conf_threshold'],
    #     iou_threshold=config['detection']['iou_threshold'],
    #     device=config['detection']['device']
    # )

    tracker = MultiObjectTracker(
        max_age=config['tracking']['max_age'],
        min_hits=config['tracking']['min_hits'],
        iou_threshold=config['tracking']['iou_threshold'],
        use_kalman=config['tracking']['use_kalman']
    )

    # Open video
    with VideoReader(input_video) as reader:
        print(f"Video info: {reader.get_info()}")

        # Initialize video writer if needed
        writer = None
        if config['video']['save_video']:
            output_fps = config['video'].get('fps') or reader.fps
            writer = VideoWriter(
                output_path=config['video']['output_path'],
                fps=output_fps,
                frame_size=(reader.width, reader.height)
            )

        # Process frames
        frame_results = {}
        frame_count = 0
        start_time = time.time()

        for frame in reader:
            frame_count += 1

            # TODO: Perform detection
            # detections = detector.detect(frame)
            detections = []  # Placeholder

            # Update tracker
            tracks = tracker.update(detections)

            # Store results
            frame_results[frame_count] = tracks

            # Visualize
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

                # TODO: Add display functionality
                # if config['video']['display']:
                #     cv2.imshow('Tracking', vis_frame)
                #     if cv2.waitKey(1) & 0xFF == ord('q'):
                #         break

            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                print(f"Processed {frame_count}/{reader.frame_count} frames ({fps:.1f} FPS)")

        # Clean up
        if writer:
            writer.release()

        # Save results
        results_dir = Path(config['output']['results_dir'])
        results_dir.mkdir(parents=True, exist_ok=True)

        results_file = results_dir / f"results.{config['output']['save_format']}"
        save_results(frame_results, results_file, format=config['output']['save_format'])

        elapsed = time.time() - start_time
        print(f"\nProcessing complete!")
        print(f"Total time: {elapsed:.2f}s")
        print(f"Average FPS: {frame_count / elapsed:.1f}")
        print(f"Results saved to: {results_file}")


def run_evaluation(config: Dict, dataset_path: str = None, results_path: str = None):
    """
    Evaluate tracking results on MOT17 dataset.

    Args:
        config: Configuration dictionary
        dataset_path: Path to MOT17 dataset (overrides config)
        results_path: Path to tracking results (overrides config)
    """
    if dataset_path:
        config['evaluation']['dataset_root'] = dataset_path

    print(f"Evaluating on MOT17 dataset: {config['evaluation']['dataset_root']}")

    # Initialize evaluator
    evaluator = MOTEvaluator(
        gt_path=Path(config['evaluation']['dataset_root']) / config['evaluation']['split'],
        pred_path=results_path or Path(config['output']['results_dir']),
        iou_threshold=config['evaluation']['iou_threshold']
    )

    # Run evaluation
    sequences = config['evaluation'].get('sequences') or None
    results = evaluator.evaluate_dataset(sequences)

    # Print results
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)

    for seq_name, metrics in results.items():
        print(f"\n{seq_name}:")
        print(f"  MOTA: {metrics['MOTA']:.2f}%")
        print(f"  MOTP: {metrics['MOTP']:.2f}%")
        print(f"  IDF1: {metrics['IDF1']:.2f}%")
        print(f"  Precision: {metrics['Precision']:.2f}%")
        print(f"  Recall: {metrics['Recall']:.2f}%")
        print(f"  FP: {metrics['FP']}, FN: {metrics['FN']}, IDs: {metrics['IDs']}")

    # Save metrics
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

    # Evaluation arguments
    parser.add_argument('--dataset', type=str, help='MOT17 dataset path')
    parser.add_argument('--results', type=str, help='Tracking results path')

    # Configuration
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                        help='Path to configuration file')

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Run appropriate mode
    if args.evaluate:
        run_evaluation(config, args.dataset, args.results)
    elif args.track or args.video:
        run_tracking(config, args.video, args.output)
    else:
        parser.print_help()
        print("\nPlease specify --track or --evaluate mode")


if __name__ == '__main__':
    main()
