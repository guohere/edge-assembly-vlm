"""Shared Qwen3-VL multi-frame conversational schema and structured JSON utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Qwen3-VL precision & memory guardrail (AGENTS.md): 256 * 32 * 32 = 262,144 pixels/frame
DEFAULT_MAX_PIXELS: int = 256 * 32 * 32
DEFAULT_NUM_FRAMES: int = 8

REQUIRED_JSON_KEYS: Tuple[str, ...] = (
    "step_label",
    "phase",
    "hands_active",
    "summary",
)

VALID_PHASES: Tuple[str, ...] = (
    "preparation",
    "subassembly",
    "fastening",
    "final_assembly",
)

CANONICAL_STEP_LABELS: Tuple[str, ...] = (
    "align_panel",
    "insert_wooden_dowel",
    "fasten_screw",
    "tighten_cam_lock",
    "attach_leg",
    "install_shelf_or_slat",
    "attach_rail_or_bracket",
)

STEP_LABEL_DEFINITIONS: Dict[str, str] = {
    "align_panel": "positioning, folding, or aligning a wooden panel/frame onto the assembly",
    "insert_wooden_dowel": "pressing wooden dowels, pegs, or pins into pre-drilled holes by hand",
    "fasten_screw": "driving or tightening screws/bolts using a hex key, screwdriver, or wrench",
    "tighten_cam_lock": "inserting or rotating circular cam-lock fasteners to lock a joint",
    "attach_leg": "inserting or attaching vertical legs, feet, or upright posts onto the base",
    "install_shelf_or_slat": "placing horizontal shelves, slats, seat/top boards, or back panels",
    "attach_rail_or_bracket": "mounting crossbars, rails, brackets, armrests, backrests, or braces",
}

SYSTEM_PROMPT: str = (
    "You are a shop-floor assembly monitoring assistant inspecting multi-frame "
    "workstation video clips. Identify the active procedural assembly step from "
    "the temporally ordered frames and respond ONLY with a valid JSON object "
    "containing keys: step_label, phase, hands_active, summary."
)


def resolve_default_output_dir(local_fallback: str = "./outputs") -> Path:
    """Return Google Drive output path on Colab when mounted, else local fallback."""
    colab_drive_root = Path("/content/drive/MyDrive")
    if colab_drive_root.exists() and colab_drive_root.is_dir():
        return colab_drive_root / "factory_video_vlm"
    return Path(local_fallback)


def build_user_instruction(allowed_labels: Optional[Sequence[str]] = None) -> str:
    """Build the structured JSON instruction with concise class definitions."""
    labels = list(allowed_labels) if allowed_labels else list(CANONICAL_STEP_LABELS)
    phases_str = ", ".join(VALID_PHASES)
    defs_lines = []
    for lbl in labels:
        desc = STEP_LABEL_DEFINITIONS.get(lbl)
        defs_lines.append(f"- {lbl}: {desc}" if desc else f"- {lbl}")
    defs_block = "\n".join(defs_lines)
    return (
        "Analyze the 8 sequential workstation frames above and classify the primary "
        "assembly step being performed by the worker.\n"
        f"Allowed step_label options:\n{defs_block}\n"
        f"Allowed phase values: [{phases_str}].\n"
        "Return ONLY valid JSON with exact keys (keep summary <= 12 words):\n"
        '{"step_label": "<label>", "phase": "<phase>", '
        '"hands_active": true, "summary": "<concise <=12 word action>"}'
    )


def format_target_json(
    step_label: str,
    phase: str,
    hands_active: bool,
    summary: str,
) -> str:
    """Serialize a structured assembly event into canonical JSON string."""
    payload = {
        "step_label": str(step_label).strip(),
        "phase": str(phase).strip(),
        "hands_active": bool(hands_active),
        "summary": str(summary).strip(),
    }
    return json.dumps(payload, ensure_ascii=False)


def format_qwen3_vl_conversation(
    frame_paths: Sequence[str | Path],
    timestamps_sec: Sequence[float],
    target: Optional[Dict[str, Any]] = None,
    allowed_labels: Optional[Sequence[str]] = None,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> List[Dict[str, Any]]:
    """Build a Qwen3-VL multi-frame conversation with explicit Text-Timestamp Alignment.

    Each frame is paired 1-to-1 with a timestamp text block (`Frame k (t=X.Xs):`)
    followed by an `image` content block capped at `max_pixels`.
    """
    if len(frame_paths) != len(timestamps_sec):
        raise ValueError(
            f"frame_paths ({len(frame_paths)}) and timestamps_sec ({len(timestamps_sec)}) "
            "must have equal length."
        )
    if len(frame_paths) == 0:
        raise ValueError("frame_paths must contain at least one frame.")
    if max_pixels <= 0 or max_pixels > DEFAULT_MAX_PIXELS:
        raise ValueError(
            f"max_pixels must be in (0, {DEFAULT_MAX_PIXELS}], got {max_pixels}."
        )

    user_content: List[Dict[str, Any]] = []
    for idx, (frame_path, ts) in enumerate(zip(frame_paths, timestamps_sec), start=1):
        user_content.append(
            {
                "type": "text",
                "text": f"Frame {idx} (t={float(ts):.1f}s):",
            }
        )
        user_content.append(
            {
                "type": "image",
                "image": Path(frame_path).as_posix(),
                "max_pixels": int(max_pixels),
            }
        )

    user_content.append(
        {
            "type": "text",
            "text": build_user_instruction(allowed_labels=allowed_labels),
        }
    )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]

    if target is not None:
        target_str = format_target_json(
            step_label=target["step_label"],
            phase=target["phase"],
            hands_active=target["hands_active"],
            summary=target["summary"],
        )
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": target_str}]}
        )

    return messages


def extract_image_entries(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract all image content blocks in order from a Qwen3-VL conversation."""
    images: List[Dict[str, Any]] = []
    for message in messages:
        content = message.get("content", [])
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "image":
                    images.append(block)
    return images


def validate_qwen3_vl_conversation(
    messages: Sequence[Dict[str, Any]],
    expected_frame_paths: Sequence[str | Path],
    expected_num_frames: int = DEFAULT_NUM_FRAMES,
    max_pixels_limit: int = DEFAULT_MAX_PIXELS,
    require_assistant: bool = True,
) -> Dict[str, Any]:
    """Verify exact alignment between Qwen3-VL image placeholders, timestamps, and frames.

    Raises ValueError on any schema or alignment violation and returns a summary dict.
    """
    if not messages or messages[0].get("role") != "system":
        raise ValueError("Conversation must begin with a 'system' message.")
    if len(messages) < 2 or messages[1].get("role") != "user":
        raise ValueError("Second message must have role 'user'.")

    user_blocks = messages[1].get("content", [])
    image_blocks = extract_image_entries(messages)

    if len(image_blocks) != expected_num_frames:
        raise ValueError(
            f"Expected {expected_num_frames} image placeholders, found {len(image_blocks)}."
        )
    if len(expected_frame_paths) != len(image_blocks):
        raise ValueError(
            f"Expected {len(expected_frame_paths)} frame paths, found {len(image_blocks)} image blocks."
        )

    # Verify each image block matches frame path, respects max_pixels, and is preceded by timestamp text.
    timestamp_blocks = [
        b
        for b in user_blocks
        if isinstance(b, dict)
        and b.get("type") == "text"
        and re.match(r"^Frame\s+\d+\s+\(t=\d+\.\ds\):$", str(b.get("text", "")))
    ]
    if len(timestamp_blocks) != len(image_blocks):
        raise ValueError(
            f"Timestamp blocks ({len(timestamp_blocks)}) do not match image blocks ({len(image_blocks)})."
        )

    for idx, (img_block, expected_path) in enumerate(zip(image_blocks, expected_frame_paths)):
        actual_path = Path(str(img_block.get("image", ""))).as_posix()
        norm_expected = Path(expected_path).as_posix()
        if actual_path != norm_expected:
            raise ValueError(
                f"Frame alignment mismatch at index {idx}: '{actual_path}' != '{norm_expected}'."
            )
        block_max_pixels = int(img_block.get("max_pixels", 0))
        if block_max_pixels <= 0 or block_max_pixels > max_pixels_limit:
            raise ValueError(
                f"Frame {idx} max_pixels ({block_max_pixels}) exceeds limit {max_pixels_limit}."
            )

    parsed_target: Optional[Dict[str, Any]] = None
    if require_assistant:
        if len(messages) < 3 or messages[2].get("role") != "assistant":
            raise ValueError("Conversation must include an 'assistant' target message.")
        assistant_blocks = messages[2].get("content", [])
        if not assistant_blocks or assistant_blocks[0].get("type") != "text":
            raise ValueError("Assistant message must contain a text JSON block.")
        parsed_target, is_valid, err = parse_structured_json(assistant_blocks[0]["text"])
        if not is_valid:
            raise ValueError(f"Assistant target JSON invalid: {err}")

    return {
        "num_image_placeholders": len(image_blocks),
        "num_timestamp_blocks": len(timestamp_blocks),
        "parsed_target": parsed_target,
    }


def _extract_json_substring(raw_text: str) -> Optional[str]:
    """Extract the first balanced JSON object from raw model output."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def parse_structured_json(
    raw_text: str,
) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """Parse and validate a VLM's structured JSON prediction.

    Returns:
        (parsed_dict_or_none, is_valid, error_message_or_none)
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, False, "Empty output string."

    candidate = _extract_json_substring(raw_text)
    if candidate is None:
        return None, False, "No JSON object found in output."

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, False, f"JSON decode error: {exc}"

    if not isinstance(parsed, dict):
        return None, False, "Top-level JSON value must be an object."

    missing = [key for key in REQUIRED_JSON_KEYS if key not in parsed]
    if missing:
        return None, False, f"Missing required keys: {missing}"

    if not isinstance(parsed["step_label"], str) or not parsed["step_label"].strip():
        return None, False, "'step_label' must be a non-empty string."
    if not isinstance(parsed["phase"], str) or not parsed["phase"].strip():
        return None, False, "'phase' must be a non-empty string."
    if not isinstance(parsed["hands_active"], bool):
        return None, False, "'hands_active' must be a boolean."
    if not isinstance(parsed["summary"], str) or not parsed["summary"].strip():
        return None, False, "'summary' must be a non-empty string."

    normalized = {
        "step_label": parsed["step_label"].strip(),
        "phase": parsed["phase"].strip(),
        "hands_active": parsed["hands_active"],
        "summary": parsed["summary"].strip(),
    }
    return normalized, True, None
