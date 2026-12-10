"""Synthetic test clips of a head seen from the back and from the side, with a known pulse.

The repo has no recordings of the back or the side of a head (UBFC-rPPG only films faces from
the front), so these clips stand in for them in the tests and for trying the demo:

    python scripts/make_head_clips.py                    # writes clips/tyl_72bpm.mp4 and clips/bok_72bpm.mp4
    python scripts/make_head_clips.py --bpm 84 --seconds 30 --out-dir clips

What is "filmed":
    tył  hair (fine dark texture) seen from behind, both ears, the bare neck, a shirt
    bok  a profile: cheek, temple, jaw and ear (skin), hair on top and at the back, a shirt

What the heart does to it, both at the given rate (plus a little heart-rate variability):
    colour  the skin gets 0.35 of one brightness level darker in green at every beat (blood
            absorbs green), a little less in red and blue: invisible, as on a real camera
    motion  the head and neck jolt up and down by ~0.25 px at every beat (the ballistocardiographic
            nod: blood pumped up the neck arteries pushes the head)

and what makes it hard, as in a real recording: breathing (the body rises and falls ~1 px at
15 breaths/min), a slow voluntary sway of the head (a few px), camera noise (sigma 1.5 levels),
8-bit rounding and the video codec. The clips are a test of the code, not of real heads.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

FRAME_W, FRAME_H = 640, 480
SAMPLE_RATE_HZ = 30.0
SKIN_RGB = (196, 146, 120)
HAIR_RGB = (52, 38, 30)
SHIRT_RGB = (70, 86, 110)
WALL_RGB = (178, 182, 186)
PULSE_GREEN_LEVELS = 0.35      # how much darker the skin gets in green at a beat, 0-255 levels
PULSE_RGB_SHARE = (0.45, 1.0, 0.35)   # red and blue change less than green (haemoglobin absorption)
NOD_PX = 0.25                  # vertical head jolt at every beat
BREATH_PX, BREATH_HZ = 1.0, 0.25
SWAY_PX, SWAY_HZ = 3.0, 0.07
NOISE_LEVELS = 1.5


def main():
    parser = argparse.ArgumentParser(description="Synthetic back / side of the head clips with a known pulse")
    parser.add_argument("--bpm", type=float, default=72.0)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--out-dir", default="clips")
    parser.add_argument("--views", nargs="+", default=["tyl", "bok"], choices=["tyl", "bok"])
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for view in args.views:
        path = out_dir / f"{view}_{args.bpm:.0f}bpm.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), SAMPLE_RATE_HZ, (FRAME_W, FRAME_H))
        for frame_rgb in render_clip(view, args.bpm, args.seconds):
            writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"Saved: {path}  ({view}, {args.bpm:.0f} BPM, {args.seconds:.0f} s)")


def render_clip(view, bpm, seconds, seed=0):
    """Yield (H, W, 3) uint8 RGB frames, one every 1/30 s."""
    rng = np.random.default_rng(seed)
    scene = build_scene(view, rng)
    n_frames = int(round(seconds * SAMPLE_RATE_HZ))
    pulse, _ = pulse_waveform(bpm, n_frames, rng)
    time_s = np.arange(n_frames) / SAMPLE_RATE_HZ
    # Camera noise: drawing 1 M random numbers per frame is the slowest step, so 32 noise frames are
    # drawn once and one of them, picked at random, is added to every frame
    noise_bank = rng.standard_normal((32, FRAME_H, FRAME_W, 3), np.float32) * np.float32(NOISE_LEVELS)
    breath_px = BREATH_PX * np.sin(2 * np.pi * BREATH_HZ * time_s)
    sway_px = SWAY_PX * np.sin(2 * np.pi * SWAY_HZ * time_s + 0.6)
    for i in range(n_frames):
        head_shift = (sway_px[i], breath_px[i] - NOD_PX * pulse[i])        # beat: head jolts upwards
        body_shift = (0.0, breath_px[i])
        colour_change = -PULSE_GREEN_LEVELS / 255.0 * pulse[i] * np.array(PULSE_RGB_SHARE, np.float32)
        frame = scene["wall"].copy()
        for layer, shift in (("body", body_shift), ("head", head_shift)):
            image = scene[layer + "_rgb"] + scene[layer + "_skin"][:, :, None] * colour_change
            image, alpha = shifted(image, shift), shifted(scene[layer + "_alpha"], shift)
            frame += (image - frame) * alpha[:, :, None]
        frame = frame * np.float32(255.0) + noise_bank[rng.integers(len(noise_bank))]
        yield np.clip(np.round(frame), 0, 255).astype(np.uint8)


def pulse_waveform(bpm, n_frames, rng):
    """A PPG-like beat shape (fundamental + a weaker second harmonic), scaled to swing 0..1 around
    its mean, with a slow +-2 BPM heart-rate drift. Returns (pulse (n_frames,), heart_rate_bpm (n_frames,))."""
    time_s = np.arange(n_frames) / SAMPLE_RATE_HZ
    heart_rate_bpm = bpm + 2.0 * np.sin(2 * np.pi * 0.03 * time_s + rng.uniform(0, 2 * np.pi))
    phase = 2 * np.pi * np.cumsum(heart_rate_bpm / 60.0) / SAMPLE_RATE_HZ
    pulse = np.sin(phase) + 0.4 * np.sin(2 * phase - 0.8)
    pulse = (pulse - pulse.mean()) / (pulse.max() - pulse.min())
    return pulse.astype(np.float32), heart_rate_bpm


def shifted(image, shift_px):
    """Move an image by a sub-pixel amount (dx, dy) with bilinear interpolation."""
    matrix = np.float32([[1, 0, shift_px[0]], [0, 1, shift_px[1]]])
    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def build_scene(view, rng):
    """Static layers, float32 in [0, 1]: the wall, the body (shirt + neck, moves with breathing)
    and the head (moves with breathing, the sway and the heartbeat). *_skin says where the pulse
    colours the skin, *_alpha where the layer covers what is behind it."""
    yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(np.float32)
    wall = np.ones((FRAME_H, FRAME_W, 3), np.float32) * np.array(WALL_RGB, np.float32) / 255.0
    wall *= (0.92 + 0.08 * (1 - yy / FRAME_H))[:, :, None]                   # light from above

    def ellipse(cx, cy, ax, ay, angle_deg=0.0):
        mask = np.zeros((FRAME_H, FRAME_W), np.float32)
        cv2.ellipse(mask, (int(cx), int(cy)), (int(ax), int(ay)), angle_deg, 0, 360, 1.0, -1, cv2.LINE_AA)
        return mask

    def textured(rgb, strength, scales=(1.2, 3.0, 8.0), streak_deg=None):
        """A colour with smooth random texture (skin pores, hair strands) so the tracker has corners."""
        noise = np.zeros((FRAME_H, FRAME_W), np.float32)
        for scale in scales:
            noise += cv2.GaussianBlur(rng.normal(0, 1, (FRAME_H, FRAME_W)).astype(np.float32), (0, 0), scale) * scale
        if streak_deg is not None:            # hair: blur along one direction -> strands
            kernel = np.zeros((15, 15), np.float32)
            kernel[7, :] = 1.0 / 15
            rotation = cv2.getRotationMatrix2D((7, 7), streak_deg, 1.0)
            noise = cv2.filter2D(noise, -1, cv2.warpAffine(kernel, rotation, (15, 15)))
        noise /= max(noise.std(), 1e-6)
        base = np.array(rgb, np.float32) / 255.0
        return np.clip(base[None, None, :] * (1 + strength * noise[:, :, None]), 0, 1)

    skin, hair, shirt = textured(SKIN_RGB, 0.04), textured(HAIR_RGB, 0.35, streak_deg=80), textured(SHIRT_RGB, 0.08)
    shading = np.clip(1.05 - 0.25 * ((xx - 320) / 220) ** 2, 0.7, 1.05)[:, :, None]   # round head: darker sides

    if view == "tyl":
        hair_mask = ellipse(320, 205, 102, 122)
        ears = np.maximum(ellipse(216, 225, 16, 30, -10), ellipse(424, 225, 16, 30, 10))
        neck = np.zeros((FRAME_H, FRAME_W), np.float32)
        cv2.rectangle(neck, (268, 290), (372, 470), 1.0, -1)
        neck = cv2.GaussianBlur(neck, (0, 0), 3)
        shirt_mask = np.zeros((FRAME_H, FRAME_W), np.float32)
        cv2.ellipse(shirt_mask, (320, 560), (250, 180), 0, 180, 360, 1.0, -1, cv2.LINE_AA)
        head_skin = ears * (1 - hair_mask)
        head_alpha = np.maximum(hair_mask, ears)
        head_rgb = hair * hair_mask[:, :, None] + skin * (1 - hair_mask)[:, :, None]
        body_skin = neck * (1 - shirt_mask)
        body_alpha = np.maximum(neck, shirt_mask)
        body_rgb = skin * (1 - shirt_mask)[:, :, None] + shirt * shirt_mask[:, :, None]
    elif view == "bok":
        face = ellipse(330, 230, 92, 118)                                        # side of the face
        nose = ellipse(232, 232, 20, 26)
        chin = ellipse(270, 320, 48, 34)
        hair_mask = np.maximum(ellipse(352, 150, 100, 62, 12), ellipse(400, 225, 46, 100, 5))
        head_outline = hair_mask.copy()
        hair_mask *= np.clip((xx - 250) / 30, 0, 1)                              # hair line above the forehead
        ear = ellipse(372, 238, 20, 34, 8)
        ear_inner = ellipse(374, 240, 9, 20, 8)
        skin_mask = np.maximum.reduce([face, nose, chin, head_outline * (1 - hair_mask)])   # forehead under the hair line
        head_alpha = np.maximum.reduce([skin_mask, hair_mask, ear])
        head_skin = np.maximum(skin_mask * (1 - hair_mask), ear)
        head_rgb = skin * shading
        head_rgb = head_rgb * (1 - hair_mask)[:, :, None] + hair * hair_mask[:, :, None]
        head_rgb = head_rgb * (1 - ear)[:, :, None] + (skin * 0.93) * ear[:, :, None]
        head_rgb *= (1 - 0.35 * ear_inner)[:, :, None]                         # shadow inside the ear
        neck = np.zeros((FRAME_H, FRAME_W), np.float32)
        cv2.fillConvexPoly(neck, np.int32([[290, 300], [390, 290], [400, 470], [300, 470]]), 1.0)
        neck = cv2.GaussianBlur(neck, (0, 0), 3)
        shirt_mask = np.zeros((FRAME_H, FRAME_W), np.float32)
        cv2.ellipse(shirt_mask, (350, 560), (220, 170), 0, 180, 360, 1.0, -1, cv2.LINE_AA)
        body_skin = neck * (1 - shirt_mask)
        body_alpha = np.maximum(neck, shirt_mask)
        body_rgb = skin * 0.9 * (1 - shirt_mask)[:, :, None] + shirt * shirt_mask[:, :, None]
    else:
        raise ValueError(f"unknown view {view!r}, expected 'tyl' or 'bok'")

    return {"wall": wall.astype(np.float32),
            "head_rgb": head_rgb.astype(np.float32), "head_alpha": head_alpha.astype(np.float32),
            "head_skin": head_skin.astype(np.float32),
            "body_rgb": body_rgb.astype(np.float32), "body_alpha": body_alpha.astype(np.float32),
            "body_skin": body_skin.astype(np.float32)}


# Where the head is in the first frame of each view, as (x, y, w, h): what a user would select.
HEAD_BOXES = {"tyl": (200, 75, 240, 260), "bok": (205, 85, 250, 270)}


if __name__ == "__main__":
    main()
