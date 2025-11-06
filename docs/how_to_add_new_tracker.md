# 如何新增追蹤器至專案：SORT 實作範例

本指南透過 SORT (Simple Online and Realtime Tracking) 的完整實作過程，展示學生如何將新的追蹤演算法整合到專案中。

---

## 概述

此範例展示了標準的軟體開發工作流程：
1. 建立功能分支
2. 實作演算法
3. 撰寫測試
4. 更新文件
5. 提交程式碼

**目標**: 讓學生了解如何貢獻新的追蹤器實作，並遵循最佳實踐。

---

## 步驟 1: 建立功能分支

```bash
# 確保在 master 分支且是最新狀態
git checkout master
git pull origin master

# 建立新的功能分支
git checkout -b feature/add-sort-tracker
```

**為什麼要用分支？**
- 隔離新功能的開發，不影響主分支
- 方便程式碼審查 (Code Review)
- 可以輕鬆放棄或重做變更

---

## 步驟 2: 了解專案結構

在開始實作前，先了解追蹤器如何整合：

### 2.1 追蹤器介面

所有追蹤器必須實作以下方法：

```python
class YourTracker:
    def __init__(self, **kwargs):
        """初始化追蹤器參數"""
        pass

    def update(self, detections: List[DetectionResult]) -> List[Track]:
        """
        接收偵測結果，回傳當前有效軌跡

        Args:
            detections: 當前影格的偵測結果

        Returns:
            tracks: 當前所有有效軌跡
        """
        pass

    def reset(self):
        """重置追蹤器內部狀態"""
        pass
```

### 2.2 資料結構

**輸入**: `DetectionResult` (from `src/detection/models.py`)
```python
@dataclass
class DetectionResult:
    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    class_id: Optional[int]
```

**輸出**: `Track` (from `src/tracking/models.py`)
```python
@dataclass
class Track:
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    class_id: int
    confidence: float
    state: TrackState
    history: List[np.ndarray]
```

---

## 步驟 3: 實作 SORT 追蹤器

### 3.1 演算法概述

SORT 結合以下技術：
1. **Kalman 濾波器**: 預測目標下一影格位置
2. **匈牙利演算法**: 將偵測與現有軌跡進行最佳匹配
3. **IOU 距離**: 計算偵測與預測框的重疊程度

### 3.2 建立檔案

建立 `src/tracking/sort_tracker.py`，包含：

**核心元件**:
- `iou_batch()`: 批次計算 IOU 矩陣
- `convert_bbox_to_z()` / `convert_x_to_bbox()`: 座標轉換
- `KalmanBoxTracker`: 單一目標的 Kalman 濾波器
- `SORTTracker`: 主要追蹤器類別

**關鍵實作要點**:

```python
class SORTTracker:
    def __init__(self, max_age=1, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age        # 軌跡最大遺失影格數
        self.min_hits = min_hits      # 軌跡需連續命中次數
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, detections):
        # 步驟 1: 預測所有現有軌跡的位置
        # 步驟 2: 使用匈牙利演算法進行資料關聯
        # 步驟 3: 更新已匹配的軌跡
        # 步驟 4: 為未匹配的偵測建立新軌跡
        # 步驟 5: 刪除遺失過久的軌跡
        # 步驟 6: 回傳有效軌跡
```

**完整實作**: 參考 `src/tracking/sort_tracker.py` (約 400 行)

### 3.3 新增相依套件

SORT 需要 FilterPy 套件來實作 Kalman 濾波器：

**更新 `requirements.txt`**:
```txt
# Tracking algorithms
filterpy>=1.4.5
```

**更新 `pyproject.toml`**:
```toml
dependencies = [
    # ... 其他相依套件
    "filterpy>=1.4.5",
]
```

**安裝套件**:
```bash
pip install filterpy>=1.4.5
# 或使用 uv
uv pip install filterpy>=1.4.5
```

---

## 步驟 4: 建立組態檔

建立 `configs/sort_config.yaml`:

```yaml
detection:
  model_path: "models/yolov8n.pt"
  conf_threshold: 0.25
  iou_threshold: 0.45
  device: "cpu"
  classes: [0]

tracking:
  implementation: "src.tracking.sort_tracker.SORTTracker"
  custom_args:
    max_age: 1        # 軌跡可遺失 1 影格
    min_hits: 3       # 需連續命中 3 次才輸出
    iou_threshold: 0.3  # IOU 匹配閾值

# ... 其他組態
```

**參數調整建議**:
- `max_age`: 值越大，軌跡越穩定但可能有更多 ID switch
- `min_hits`: 值越大，誤檢越少但新軌跡反應較慢
- `iou_threshold`: 值越高，匹配越嚴格

---

## 步驟 5: 撰寫單元測試

建立 `tests/test_tracking_sort.py`，涵蓋：

### 5.1 基礎功能測試

```python
def test_sort_tracker_init():
    """測試追蹤器初始化"""
    tracker = SORTTracker(max_age=3, min_hits=2, iou_threshold=0.3)
    assert tracker.max_age == 3
    assert tracker.min_hits == 2
    assert len(tracker.trackers) == 0

def test_sort_tracker_single_detection():
    """測試單一偵測的追蹤"""
    tracker = SORTTracker(max_age=1, min_hits=1)
    det = DetectionResult(
        bbox=np.array([10.0, 20.0, 50.0, 80.0]),
        confidence=0.9,
        class_id=0
    )
    tracks = tracker.update([det])
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
```

### 5.2 進階功能測試

- `test_sort_tracker_association()`: 測試軌跡關聯
- `test_sort_tracker_track_deletion()`: 測試軌跡刪除
- `test_sort_tracker_min_hits()`: 測試 min_hits 過濾
- `test_sort_tracker_reset()`: 測試重置功能

### 5.3 邊界條件測試

```python
def test_sort_tracker_empty_detections():
    """測試空偵測列表"""
    tracker = SORTTracker()
    tracks = tracker.update([])
    assert len(tracks) == 0  # 不應拋出錯誤

def test_iou_batch():
    """測試 IOU 計算正確性"""
    bbox1 = np.array([[0, 0, 10, 10]])
    bbox2 = np.array([[0, 0, 10, 10]])
    iou = iou_batch(bbox1, bbox2)
    assert np.isclose(iou[0, 0], 1.0)
```

**執行測試**:
```bash
pytest tests/test_tracking_sort.py -v
```

---

## 步驟 6: 端對端測試

### 6.1 執行追蹤

```bash
# 方法 1: 使用組態檔
python main.py --config configs/sort_config.yaml --track \
    --video_input data/raw/test_video.mp4

# 方法 2: 命令列參數
python main.py --track \
    --tracking_implementation "src.tracking.sort_tracker.SORTTracker" \
    --video_input data/raw/test_video.mp4
```

### 6.2 執行評估

```bash
# 在 MOT17 資料集上評估
python main.py --config configs/sort_config.yaml --evaluate
```

### 6.3 驗證輸出

檢查以下檔案：
- `data/results/sort_results.txt` - MOT 格式的追蹤結果
- `data/results/output_sort.mp4` - 視覺化影片
- `data/results/metrics.json` - 評估指標

**預期指標** (MOT17-02-DPM 參考值):
- MOTA: ~30-40%
- MOTP: ~70-75%
- IDF1: ~40-50%

---

## 步驟 7: 更新文件

### 7.1 更新 `docs/student_guide.md`

在「切換追蹤器」章節新增 SORT 選項：

```yaml
tracking:
  implementation: "src.tracking.sort_tracker.SORTTracker"
  custom_args:
    max_age: 1
    min_hits: 3
    iou_threshold: 0.3
```

### 7.2 更新 `README.md`

在「可用追蹤器」章節新增：

```markdown
## 可用追蹤器

- **SORT**: 經典的 tracking-by-detection 演算法
  - 組態檔: `configs/sort_config.yaml`
  - 參數: max_age, min_hits, iou_threshold
```

---

## 步驟 8: 提交程式碼

### 8.1 檢查變更

```bash
git status
git diff
```

### 8.2 暫存檔案

```bash
git add src/tracking/sort_tracker.py
git add configs/sort_config.yaml
git add tests/test_tracking_sort.py
git add requirements.txt pyproject.toml
git add docs/student_guide.md
git add docs/how_to_add_new_tracker.md
```

### 8.3 建立提交

```bash
git commit -m "feat: add SORT tracker implementation

- Implement SORT tracker with Kalman filter
- Add IOU-based Hungarian matching
- Create SORT configuration file
- Add comprehensive unit tests
- Update student documentation
- Add implementation guide for students

This serves as an example for students to learn how to
integrate new tracking algorithms into the project.
"
```

### 8.4 推送到遠端

```bash
git push -u origin feature/add-sort-tracker
```

---

## 步驟 9: 建立 Pull Request

### 9.1 使用 GitHub CLI

```bash
gh pr create --title "feat: Add SORT tracker implementation" \
  --body "## Summary
- Implemented SORT tracker with Kalman filter and Hungarian matching
- Added configuration file and comprehensive tests
- Updated documentation with usage examples

## Testing
- All unit tests pass (15/15)
- Tested on MOT17-02-DPM sequence
- MOTA: ~35%, MOTP: ~72%, IDF1: ~45%

## Documentation
- Updated student guide with SORT usage
- Created implementation guide for future contributors

This PR serves as a complete example for students learning to add new trackers."
```

### 9.2 程式碼審查要點

PR 審查者應檢查：
- [ ] 程式碼遵循專案風格（中文註解、docstrings）
- [ ] 所有測試通過
- [ ] 新增適當的單元測試
- [ ] 文件已更新
- [ ] 組態檔格式正確
- [ ] 無不必要的相依套件

---

## 學習重點總結

透過這個範例，學生學習到：

### 技術能力
1. **演算法實作**: Kalman 濾波器、匈牙利演算法、資料關聯
2. **軟體工程**: 模組化設計、測試驅動開發、文件撰寫
3. **專案整合**: 組態管理、套件相依、工廠模式

### 開發流程
1. **Git 工作流程**: 功能分支、提交訊息、Pull Request
2. **測試實踐**: 單元測試、邊界測試、端對端驗證
3. **文件維護**: 技術文件、使用範例、API 說明

### 多目標追蹤概念
1. **Tracking-by-Detection**: 偵測 → 預測 → 關聯 → 更新
2. **狀態估計**: Kalman 濾波器的應用
3. **資料關聯**: 成本矩陣與最佳匹配
4. **軌跡管理**: 建立、更新、刪除的生命週期

---

## 進階挑戰

完成 SORT 後，學生可以嘗試：

1. **DeepSORT**: 加入 Re-ID 特徵進行外觀匹配
2. **OC-SORT**: 改進 SORT 的遮擋處理
3. **StrongSORT**: 結合多種技術提升效能
4. **自訂演算法**: 設計自己的追蹤策略

每個新演算法都可以遵循相同的流程：
1. 建立分支
2. 實作演算法
3. 撰寫測試
4. 更新文件
5. 提交審查

---

## 參考資源

- **SORT 論文**: Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016
- **Kalman Filter**: Welch & Bishop, "An Introduction to the Kalman Filter"
- **Hungarian Algorithm**: Kuhn, "The Hungarian Method for Assignment Problems"
- **MOT Metrics**: Bernardin & Stiefelhagen, "Evaluating Multiple Object Tracking Performance"

---

**祝學習順利！** 如有問題，請參考 `docs/student_guide.md` 或提出 Issue 討論。
