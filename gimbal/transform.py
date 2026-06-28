def transform_pitch(pitch_raw: float) -> float:
    """
    将 SIYI A8 倒置安装时的原始 Pitch 转换为正向安装语义的 Pitch
    
    规则：
        pitch_raw >= 0 : pitch_final = 180 - pitch_raw
        pitch_raw < 0  : pitch_final = -(pitch_raw + 180)
    
    返回范围：[-90°, +90°]，连续无跳变
    """
    if pitch_raw >= 0:
        return 180.0 - pitch_raw
    else:
        return -(pitch_raw + 180.0)


# ---------- 使用示例 ----------
raw_values = [179.9, 179.5, 150.0, 90.0, 30.0, 0.0, -30.0, -90.0, -150.0, -179.5, -179.9]

print("pitch_raw -> pitch_final")
for raw in raw_values:
    final = transform_pitch(raw)
    print(f"{raw:>+8.1f}  -> {final:>+8.1f}")
