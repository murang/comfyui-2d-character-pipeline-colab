"""Wan I2V motion prompts for a single full-body character reference."""

_ACTIONS = {
    "idle_breathing": (
        "待机呼吸",
        "Standing in place, the character slowly inhales. The chest rises slightly "
        "and the shoulders lift, then settle on the exhale. Both feet stay planted. "
        "Finish in the starting pose for a gentle idle loop.",
    ),
    "sprint_stop": (
        "疾跑急停",
        "The character leans forward and pushes off. Two quick running strides "
        "follow, knees lifting and opposite arms pumping. The lead foot lands "
        "ahead of the hips to brake; the torso rocks back, then settles upright. "
        "Travel only a short distance across the frame.",
    ),
    "jump_land": (
        "起跳落地",
        "The character bends both knees and draws the arms back. Both feet push "
        "off together for a vertical jump, arms swinging up. At the apex a clear "
        "gap shows beneath both feet. Land on the original spot, bend the knees "
        "to absorb the impact, then stand tall again.",
    ),
    "dodge_roll": (
        "闪避翻滚",
        "The character lowers into a crouch, tucks the head, and makes one "
        "compact forward roll across a shoulder. The rounded back and hips pass "
        "over in sequence. Both feet return underneath the body, finishing in "
        "a balanced crouch a short distance from the starting spot.",
    ),
    "spin_jump": (
        "转身旋跳",
        "The character dips and winds the shoulders, then springs straight up. "
        "Rotate once around the upright body axis while airborne: the back "
        "briefly faces the viewer before the original facing returns. Land with "
        "knees flexed and spread the arms to balance.",
    ),
    "wave_bow": (
        "挥手鞠躬",
        "The character raises one hand beside the head and waves it twice. "
        "Lower the hand to the side, then bow from the waist with feet planted. "
        "Hold the lowest point briefly and straighten into the initial stance.",
    ),
}

MOTIONS = {key: label for key, (label, _) in _ACTIONS.items()}

_REFERENCE = (
    "One continuous full-body shot of the single character from the input image. "
    "Keep exactly the proportions, facial details, outfit, accessories, colors "
    "and drawing style visible in the reference. Keep the entire silhouette "
    "visible with room for the movement. Fixed camera, constant scale, plain "
    "background and consistent lighting throughout."
)
DEFAULT_NEGATIVE = (
    "identity change, costume change, palette shift, added props, extra characters, "
    "duplicate body, extra limbs, detached limbs, ghost trails, foot sliding, "
    "camera movement, zoom, cuts, clipped feet, cropped head, flicker, text, watermark"
)


def motion_prompts(key: str) -> tuple[str, str]:
    if key not in _ACTIONS:
        raise ValueError(f"Unknown motion {key!r}. Choose one of: {', '.join(MOTIONS)}")
    _, action = _ACTIONS[key]
    return f"{action} {_REFERENCE}", DEFAULT_NEGATIVE
