def transform_pitch(pitch_raw: float) -> float:
    """
    正向：将 SIYI A8 倒置安装时的原始 Pitch 转换为正向安装语义的 Pitch
    """
    if pitch_raw >= 0:
        return 180.0 - pitch_raw
    else:
        return -(pitch_raw + 180.0)


def inverse_transform_pitch(pitch_final: float) -> float:
    """
    反向：将正向安装语义的 Pitch 还原为 SIYI A8 倒置安装时的原始 Pitch_raw
    """
    if pitch_final > 0:
        return 180.0 - pitch_final
    else:
        return -pitch_final - 180.0


# ---------- 验证 ----------
test_values = [0.1, 0.5, 30.0, 60.0, 85.0, 90.0, -0.1, -0.5, -30.0, -60.0, -85.0, -90.0]

print("pitch_final -> pitch_raw (还原)")
print("-" * 44)
for final in test_values:
    raw = inverse_transform_pitch(final)
    # 验证：再正向变换回去
    check = transform_pitch(raw)
    match = abs(check - final) < 1e-9
    print(f"{final:>+8.1f}  -> {raw:>+10.1f}  {'✅' if match else '❌'}")
