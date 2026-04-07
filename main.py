"""
Script Analyzer API
-------------------
輸入劇本文字，回傳製作資訊：
- 場次數量
- 主要角色清單（出場次數）
- 內景 / 外景比例
- 日景 / 夜景比例
- 預估拍攝天數
- 拍攝地點清單
- 中文摘要
"""

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import re
import math

app = FastAPI(
    title="Script Analyzer API",
    description="影視劇本分析工具。輸入劇本文字，自動回傳場次、角色、景別比例與預估拍攝天數。",
    version="1.0.0"
)

# ──────────────────────────────────────────
# 資料結構定義
# ──────────────────────────────────────────

class ScriptInput(BaseModel):
    script: str  # 完整劇本文字

class CharacterInfo(BaseModel):
    name: str           # 角色名稱
    appearances: int    # 出場次數

class ScriptAnalysis(BaseModel):
    scene_count: int                     # 總場次數
    characters: List[CharacterInfo]      # 角色清單（依出場次數排序）
    interior_pct: float                  # 內景百分比
    exterior_pct: float                  # 外景百分比
    day_pct: float                       # 日景百分比
    night_pct: float                     # 夜景百分比
    estimated_shooting_days: int         # 預估拍攝天數
    locations: List[str]                 # 拍攝地點清單
    summary: str                         # 中文摘要


# ──────────────────────────────────────────
# 場次解析邏輯
# ──────────────────────────────────────────

def parse_scenes(script: str):
    """
    解析場景標頭，同時支援：
    - 英文格式：INT. COFFEE SHOP - DAY
    - 中文格式：內景 咖啡廳 - 日
    回傳 list of (int_ext, location, time)
    """
    scenes = []

    # 英文格式
    en_pattern = re.compile(
        r'^(INT\.|EXT\.|INT/EXT\.|I/E\.)\s+(.+?)\s*[-–—]\s*'
        r'(DAY|NIGHT|MORNING|EVENING|DUSK|DAWN|CONTINUOUS|LATER|MAGIC HOUR)',
        re.MULTILINE | re.IGNORECASE
    )
    for m in en_pattern.finditer(script):
        int_ext = m.group(1).upper().rstrip('.')
        location = m.group(2).strip().title()
        time_of_day = m.group(3).upper()
        scenes.append((int_ext, location, time_of_day))

    # 中文格式
    zh_pattern = re.compile(
        r'^(內景|外景|内景|INT|EXT)\s+(.+?)\s*[-–—]\s*(日|夜|早晨|傍晚|黃昏|黄昏)',
        re.MULTILINE
    )
    for m in zh_pattern.finditer(script):
        raw = m.group(1)
        int_ext = 'INT' if raw in ('內景', '内景', 'INT') else 'EXT'
        location = m.group(2).strip()
        time_of_day = m.group(3)
        scenes.append((int_ext, location, time_of_day))

    return scenes


# ──────────────────────────────────────────
# 角色解析邏輯
# ──────────────────────────────────────────

EXCLUDED_CAPS = {
    'INT', 'EXT', 'FADE', 'CUT', 'DISSOLVE', 'TITLE',
    'END', 'CONTINUED', 'SMASH', 'BACK', 'OVER', 'THE',
    'CLOSE', 'INSERT', 'POV', 'WIDE', 'ANGLE', 'WE', 'TO'
}

def parse_characters(script: str) -> List[CharacterInfo]:
    """
    找出劇本中的角色名稱（英文全大寫、中文角色名稱前有括號或冒號）。
    """
    char_counts = {}

    # 英文格式：全大寫的獨立行（最多3個單字）
    en_char = re.compile(r'^([A-Z][A-Z\s]{1,30})(?:\s*\([^)]+\))?\s*$', re.MULTILINE)
    for m in en_char.finditer(script):
        name = m.group(1).strip()
        words = name.split()
        if len(words) <= 3 and not any(w in EXCLUDED_CAPS for w in words):
            char_counts[name] = char_counts.get(name, 0) + 1

    # 中文格式：「角色名：」或「【角色名】」
    zh_char = re.compile(r'(?:^|\n)【(.{1,10})】|^(.{1,10})：', re.MULTILINE)
    for m in zh_char.finditer(script):
        name = (m.group(1) or m.group(2) or '').strip()
        if name and len(name) >= 2:
            char_counts[name] = char_counts.get(name, 0) + 1

    # 整理並排序
    result = [
        CharacterInfo(name=k, appearances=v)
        for k, v in sorted(char_counts.items(), key=lambda x: -x[1])
    ]
    return result[:15]  # 最多回傳 15 個角色


# ──────────────────────────────────────────
# 拍攝天數估算
# ──────────────────────────────────────────

def estimate_shooting_days(scene_count: int, ext_count: int) -> int:
    """
    業界粗估：
    - 平均每天拍攝 3 個場次（電影），電視劇約 5 個
    - 外景場次通常多花 20% 時間（移動、佈景）
    - 最少 1 天
    """
    base_days = scene_count / 3.0
    ext_penalty = (ext_count / max(scene_count, 1)) * base_days * 0.2
    total = base_days + ext_penalty
    return max(1, math.ceil(total))


# ──────────────────────────────────────────
# 主要 API 端點
# ──────────────────────────────────────────

@app.post("/predict", response_model=ScriptAnalysis)
async def analyze_script(input: ScriptInput):
    """
    輸入完整劇本文字，回傳場次分析結果。

    **支援格式：**
    - 英文劇本：INT./EXT. 格式
    - 中文劇本：內景/外景 格式

    **回傳欄位說明：**
    - scene_count：總場次數
    - characters：角色清單，依出場次數由多到少排列
    - interior_pct / exterior_pct：內外景百分比（加總不一定 100%，因部分格式無法判別）
    - day_pct / night_pct：日夜景百分比
    - estimated_shooting_days：依業界慣例估算的拍攝天數
    - locations：不重複的拍攝地點清單
    - summary：中文摘要
    """
    script = input.script.strip()
    if not script:
        return ScriptAnalysis(
            scene_count=0, characters=[], interior_pct=0, exterior_pct=0,
            day_pct=0, night_pct=0, estimated_shooting_days=0,
            locations=[], summary="劇本內容為空。"
        )

    # 1. 場次解析
    scenes = parse_scenes(script)
    scene_count = len(scenes) if scenes else 0

    # 2. 內外景統計
    int_count = sum(1 for s in scenes if s[0] in ('INT', 'INT/EXT'))
    ext_count = sum(1 for s in scenes if s[0] in ('EXT', 'INT/EXT'))

    # 3. 日夜景統計
    day_keywords = {'DAY', 'MORNING', 'DAWN', 'DUSK', 'MAGIC HOUR', '日', '早晨', '傍晚', '黃昏', '黄昏'}
    night_keywords = {'NIGHT', 'EVENING', '夜'}
    day_count = sum(1 for s in scenes if s[2].upper() in day_keywords)
    night_count = sum(1 for s in scenes if s[2].upper() in night_keywords)

    # 4. 地點清單（去重、排序）
    locations = sorted(set(s[1] for s in scenes))

    # 5. 角色清單
    characters = parse_characters(script)

    # 6. 預估拍攝天數
    estimated_days = estimate_shooting_days(scene_count, ext_count) if scene_count > 0 else 0

    # 7. 百分比計算
    def pct(count, total):
        return round(count / total * 100, 1) if total > 0 else 0.0

    interior_pct = pct(int_count, scene_count)
    exterior_pct = pct(ext_count, scene_count)
    day_pct = pct(day_count, scene_count)
    night_pct = pct(night_count, scene_count)

    # 8. 中文摘要
    top_chars = "、".join(c.name for c in characters[:3]) if characters else "（未偵測到）"
    summary = (
        f"共 {scene_count} 個場次，{len(locations)} 個拍攝地點，"
        f"內景 {interior_pct}% / 外景 {exterior_pct}%，"
        f"日景 {day_pct}% / 夜景 {night_pct}%。"
        f"主要角色：{top_chars}。"
        f"預估拍攝天數約 {estimated_days} 天。"
    )

    return ScriptAnalysis(
        scene_count=scene_count,
        characters=characters,
        interior_pct=interior_pct,
        exterior_pct=exterior_pct,
        day_pct=day_pct,
        night_pct=night_pct,
        estimated_shooting_days=estimated_days,
        locations=locations,
        summary=summary
    )


# ──────────────────────────────────────────
# 健康檢查端點
# ──────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "name": "Script Analyzer API",
        "version": "1.0.0",
        "usage": "POST /predict with JSON body: {\"script\": \"...\"}",
        "docs": "/docs"
    }

@app.get("/health")
async def health():
    return {"status": "ok"}
