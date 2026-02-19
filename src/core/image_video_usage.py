import torch
import torch.nn.functional as F
import os
import time
import numpy as np
from src.models.qwen3_vl_embedding import Qwen3VLEmbedder

# ------------------------------------------------------------------
# 1. 參數配置
# ------------------------------------------------------------------
DATA_DIR = "image"           # 存放媒體檔案的資料夾
SEARCH_QUERY = "long hair girl"
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.webp')
VID_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

# 推論參數
MAX_FRAMES = 8              # 影片取樣幀數
FPS_RATE = 1.0              # 影片取樣頻率
MODEL_PATH = "Qwen/Qwen3-VL-Embedding-2B"

def get_perf_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()

# ------------------------------------------------------------------
# 2. 初始化模型
# ------------------------------------------------------------------
print(f"🚀 正在載入模型: {MODEL_PATH}...")
t_load_s = get_perf_time()
model = Qwen3VLEmbedder(
    model_name_or_path=MODEL_PATH, 
    dtype=torch.bfloat16, 
    device_map="auto"
)
print(f"✅ 模型載入完成，耗時: {get_perf_time() - t_load_s:.2f}s\n")

# ------------------------------------------------------------------
# 3. 編碼文字查詢 (Query)
# ------------------------------------------------------------------
print(f"🎯 正在編碼搜尋指令: '{SEARCH_QUERY}'")
with torch.no_grad():
    query_input = [{"text": SEARCH_QUERY, "instruction": "Retrieve media that matches this description."}]
    query_emb = model.process(query_input)
    query_emb = F.normalize(query_emb, p=2, dim=1)

# ------------------------------------------------------------------
# 4. 批次處理媒體檔案 (混合掃描)
# ------------------------------------------------------------------
all_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(IMG_EXTS + VID_EXTS)]
print(f"📂 找到 {len(all_files)} 個媒體檔案，開始分析...\n")

raw_results = []
stats = {"IMAGE": {"time": 0, "count": 0}, "VIDEO": {"time": 0, "count": 0}}

t_batch_start = get_perf_time()

for f_name in all_files:
    f_path = os.path.abspath(os.path.join(DATA_DIR, f_name))
    is_vid = f_name.lower().endswith(VID_EXTS)
    m_type = "VIDEO" if is_vid else "IMAGE"
    
    t_start = get_perf_time()
    try:
        with torch.no_grad():
            # 準備輸入格式
            inputs = [{
                "image" if not is_vid else "video": f_path,
                "instruction": "Retrieve media that matches this description.",
            }]
            if is_vid:
                inputs[0].update({"fps": FPS_RATE, "max_frames": MAX_FRAMES})
            
            # 推論
            emb = model.process(inputs)
            emb = F.normalize(emb, p=2, dim=1)
            score = (query_emb @ emb.T).item()
            
            elapsed = get_perf_time() - t_start
            raw_results.append({"name": f_name, "score": score, "type": m_type})
            
            # 更新統計
            stats[m_type]["time"] += elapsed
            stats[m_type]["count"] += 1
            
            print(f"[{m_type}] {f_name:<25} | 分數: {score:.4f} | 耗時: {elapsed:.2f}s")
            
    except Exception as e:
        print(f"❌ 處理 {f_name} 失敗: {e}")

t_batch_end = get_perf_time()

# ------------------------------------------------------------------
# 5. Z-Score 模態校準 (解決影片分數虛高關鍵)
# ------------------------------------------------------------------
def calibrate_modality(results):
    img_scores = [r['score'] for r in results if r['type'] == 'IMAGE']
    vid_scores = [r['score'] for r in results if r['type'] == 'VIDEO']
    
    # 計算各模態平均值與標準差
    cal_map = {
        'IMAGE': {'mean': np.mean(img_scores) if img_scores else 0, 'std': np.std(img_scores) if img_scores else 1},
        'VIDEO': {'mean': np.mean(vid_scores) if vid_scores else 0, 'std': np.std(vid_scores) if vid_scores else 1}
    }
    
    for r in results:
        m_type = r['type']
        m_stats = cal_map[m_type]
        # Z-Score 公式: 代表該檔案在同類模態中偏離平均值多少個標準差
        r['calibrated_score'] = (r['score'] - m_stats['mean']) / (m_stats['std'] + 1e-6)
    
    return results

calibrated_results = calibrate_modality(raw_results)
# 依據校準分數排序
calibrated_results.sort(key=lambda x: x['calibrated_score'], reverse=True)

# ------------------------------------------------------------------
# 6. 最終報告輸出
# ------------------------------------------------------------------
print("\n" + "="*85)
print(f"📊 綜合檢索報告 (已完成模態校準)")
print("-" * 85)
print(f"總處理時間: {t_batch_end - t_batch_start:.2f} 秒")
for m in ["IMAGE", "VIDEO"]:
    if stats[m]["count"] > 0:
        avg = stats[m]["time"] / stats[m]["count"]
        print(f"{m:<6} 處理: {stats[m]['count']:>3} 個 | 平均耗時: {avg:.4f}s")

print("-" * 85)
print(f"{'Rank':<5} | {'Raw Sc':<8} | {'Calib Sc':<10} | {'Type':<6} | {'File Name'}")
print("-" * 85)

for i, res in enumerate(calibrated_results[:10]):
    match_tag = "🏀" if res['calibrated_score'] > 1.0 else "  " # 校準分大於 1 通常是顯著相關
    print(f"{i+1:<5} | {res['score']:.4f} | {res['calibrated_score']:>10.4f} | {res['type']:<6} | {match_tag} {res['name']}")
print("="*85 + "\n")