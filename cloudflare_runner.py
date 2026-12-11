"""
cloudflare_runner.py
Image generation via Cloudflare Workers AI — replaces pollinations_runner.py
entirely, as the deliberate quality-over-Pollinations trade-off.

WHY THE SWITCH: Pollinations' free "flux" is the schnell variant — distilled
to render in 4 steps, built for speed over fidelity. Cloudflare's
stable-diffusion-xl-base-1.0 runs a genuinely full 20-step diffusion
process — structurally a different (higher-detail, better-delineated)
trade-off, at the cost of being slower and metered by a daily quota rather
than Pollinations' confusing one-time Pollen credit.

UPDATE (current design): Flux-schnell is now the PRIMARY model, chosen so a
full ~180-image video fits in one click. Phoenix/SDXL cost far more Neurons
per image and all Cloudflare models share the same daily pool, so a
best-first chain through them cannot finish a video in one day. The notes
below describe the original SDXL-first design and are kept for context.

THE QUOTA: 10,000 free Neurons/day, no credit card, resetting at 00:00 UTC.
Full-step SDXL costs meaningfully more Neurons per image than a 4-step
model — expect on the rough order of 40-50 SDXL images per day before the
free allocation runs out for that day. This is a genuine constraint, not a
bug: once exhausted, remaining scenes fail and simply stay parked. Thanks
to the B2 persistence layer, there's nothing to do about that except come
back after the next UTC reset and click Resume — generation continues
exactly where it stopped, no re-work, no manual bookkeeping.

MODEL HIERARCHY (best first, automatic fallback down the list):
  1. @cf/leonardo/phoenix-1.0      — Leonardo's own flagship model, now
                                      offered via Cloudflare; not available
                                      on every account, so this is a bonus
                                      if it works, not a guarantee.
  2. @cf/stabilityai/stable-diffusion-xl-base-1.0 — the confirmed, reliable,
                                      full-step-diffusion workhorse.
  3. @cf/black-forest-labs/flux-1-schnell — fast last resort, keeps a batch
                                      moving if SDXL itself is unavailable.

Same resumable / non-blocking-failure / automatic-retry-round design as the
Pollinations version it replaces: a failed scene is parked and retried
later without blocking the scenes after it, and successes always land
under their correct scene_id filename so they slot into the right place
in the video.
"""

import os
import time
import json
import random
import hashlib
import tempfile
import shutil

RUNS_DIR = os.path.join(tempfile.gettempdir(), "pipeline_runs")

API_BASE = "https://api.cloudflare.com/client/v4/accounts"

# Order matters. All Cloudflare models draw from ONE shared 10,000 Neuron/day
# pool, so the primary must be cheap enough to finish a whole video in a
# single run. Flux-schnell (~60 Neurons/image by Cloudflare's published
# pricing) is that model; Phoenix (hundreds of Neurons/image) is not.
# SDXL is only a fallback if Flux itself is unavailable on the account.
MODEL_CANDIDATES = [
    # Stable Diffusion XL was retired by Cloudflare on 2026-11-20, so Flux schnell is the only model left.
    "@cf/black-forest-labs/flux-1-schnell",
]

FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"
FLUX_STEPS = 4            # documented default; max is 8 (each step costs Neurons)
FLUX_MAX_PROMPT_CHARS = 2000   # API limit is 2048

RETRY_ROUNDS = 5

# Cloudflare's documented rate limit for these models is generous (720/min)
# — the real constraint is the daily Neuron budget, not request pace, so
# pacing here just avoids hammering the API pointlessly, not rationing.
FLOOR_RPM = 20
CEILING_RPM = 240
START_RPM = 90

IMAGE_WIDTH = 1024
IMAGE_HEIGHT = 1024
NUM_STEPS = 20  # SDXL's documented maximum — full diffusion, not distilled

MIN_VALID_IMAGE_BYTES = 2000

# Applied to every style, on top of that style's own specific negative
# prompt. Grouped by the actual failure categories seen in real output
# (including a fused/malformed-anatomy creature confirmed from a real
# generated video) — a short generic negative prompt is not enough to
# reliably suppress anatomical distortion; it needs to name the specific
# failure modes.
UNIVERSAL_NEGATIVE = (
    "two heads, multiple heads, extra heads, duplicate head, second head, "
    "conjoined, siamese twins, extra limbs, missing limbs, extra legs, "
    "extra arms, too many legs, too many arms, fused limbs, merged limbs, "
    "melted limbs, floating limbs, disconnected limbs, malformed hands, "
    "extra fingers, missing fingers, fused fingers, mutated hands, "
    "disfigured face, asymmetric face, distorted face, warped face, "
    "melted face, deformed body, mutated anatomy, bad anatomy, "
    "anatomically incorrect, disproportionate body, elongated body, "
    "warped proportions, extra body parts, malformed anatomy, "
    "cloned face, duplicate body parts, "
    "text, words, letters, numbers, typography, captions, subtitles, "
    "watermark, logo, signature, username, stamp, garbled text, "
    "illegible text, "
    "blurry, out of focus, low resolution, pixelated, jpeg artifacts, "
    "compression artifacts, noise, grain, low contrast, washed out, "
    "muddy colors, overexposed, underexposed, flat lighting, no depth, "
    "smudged, smeared, muddled details, undefined edges, "
    "cropped, out of frame, cut off, duplicate, cloned, tiling, collage, "
    "multiple panels, split screen, extra background elements, "
    "worst quality, low quality, poorly drawn, ugly"
)

STYLE_PRESETS = {
    "Money POV Cartoon (clean 2D, warm light)": {
        "scene_first": True,
        "style": (
            "Style: clean modern 2D cartoon illustration with thin dark "
            "outlines, smooth soft cel shading, simple friendly faces with "
            "round eyes, natural proportions, warm golden light and rich "
            "natural colors, tidy composition. Every person in the scene is "
            "shown clearly and large in the foreground."
        ),
        "prompt": (
            "Clean modern 2D cartoon illustration with thin dark outlines, "
            "smooth soft cel shading, simple friendly faces, warm golden "
            "light. Scene: "
        ),
        "negative": (
            "photorealistic, 3d render, cgi, photography, anime, chibi, "
            "heavy black outlines, harsh shading, neon colors, "
            "oversaturated, glossy, airbrushed, sexualized, exaggerated "
            "anatomy, blurry, low detail, abstract, text, letters, words, "
            "watermark, extra limbs, extra fingers, two heads, merged "
            "figures, empty street, no people"
        ),
    },
    "Stick Figure": {
        "prompt": (
            "Simple hand-drawn stick figure illustration, whiteboard-animation "
            "look. One stick figure with a round white head, a bold even black "
            "outline, two small solid black dot eyes, a tiny line mouth and a "
            "clear simple expression. Thin straight black line body, arms and "
            "legs all the same stroke width, hands and feet as small hooked "
            "lines with no fingers, long slim proportions. Clean off-white "
            "paper background with a faint paper texture and lots of empty "
            "space. At most one or two simple props drawn in the same black "
            "line, with one flat accent color only if needed (red, yellow or "
            "green). A thin ground line with a soft grey shadow when the "
            "figure stands. Flat minimalist drawing, no shading, no gradients, "
            "no background scenery. Scene: "
        ),
        "negative": (
            "photorealistic, 3d render, realistic skin, realistic anatomy, "
            "shading, gradient, painting, watercolor, airbrush, soft focus, "
            "blurry, abstract, amorphous blob, noise, complex detail, "
            "photography, cinematic lighting, film grain, colored clothing, "
            "detailed face, nose, ears, hair, fingers, muscles, realistic "
            "human, anime, cartoon character with detailed features, busy "
            "background, scenery, multiple figures merged together"
        ),
    },
    "Stick Figure Doodle (colour scenes)": {
        "prompt": (
            "Simple hand-drawn doodle cartoon with flat colors, whiteboard-"
            "animation look. The hero is a stick-figure person: round white "
            "head with a bold black outline, two small black dot eyes, a tiny "
            "line mouth, thin black line body and limbs, hands and feet as "
            "simple hooked lines, wearing only the items the scene names. "
            "Scenery and props are drawn in the same loose doodle style with "
            "thick black outlines and simple flat color fills: green grass, "
            "blue sky, grey roads, houses and objects, minimal detail, no "
            "shading, no gradients. Bright clean colors, one clear focal "
            "subject. Scene: "
        ),
        "negative": (
            "photorealistic, 3d render, realistic anatomy, shading, gradient, "
            "painting, watercolor, airbrush, anime, detailed face, fingers, "
            "muscles, realistic human, cinematic lighting, film grain, "
            "blurry, noise, text, letters, words, extra limbs, two heads"
        ),
    },
    "Anime / Hand-Painted (Ghibli-inspired)": {
        "prompt": (
            "Hand-painted 2D animated-film still in a soft, warm, "
            "Ghibli-inspired style. Gentle watercolor-like painted "
            "backgrounds with rich natural greens, bright blue skies and "
            "puffy white cumulus clouds, or warm earthy interiors in muted "
            "ochre, brown and olive. Characters have simple clean thin dark "
            "outlines, large expressive eyes with a small highlight, "
            "natural everyday proportions, soft flat cel shading and "
            "slightly muted warm colors. Calm storybook atmosphere, soft "
            "natural light, detailed painterly backgrounds, one clear "
            "focal subject. Scene: "
        ),
        "negative": (
            "photorealistic, 3d render, cgi, photography, western cartoon, "
            "comic book, heavy black outlines, harsh shading, neon colors, "
            "oversaturated, glossy, airbrushed, chibi, sexualized, "
            "exaggerated anatomy, overly detailed face, blurry, low detail, "
            "abstract"
        ),
    },
    "1980s Retro Anime": {
        "prompt": (
            "1980s retro anime style, grainy film texture, bold cel-shaded "
            "colors, vintage VHS aesthetic. Scene: "
        ),
        "negative": "modern digital art, 3d render, photorealistic, blurry, low detail",
    },
    "Watercolor": {
        "prompt": (
            "Soft watercolor painting, gentle visible brush strokes, muted "
            "pastel color palette. Scene: "
        ),
        "negative": "photorealistic, 3d render, digital vector art, hard edges, blurry",
    },
    "Comic Book": {
        "prompt": (
            "Bold comic book illustration, heavy ink outlines, halftone "
            "shading, vibrant saturated colors. Scene: "
        ),
        "negative": "photorealistic, 3d render, watercolor, soft focus, blurry, muted colors",
    },
    "Photorealistic": {
        "prompt": (
            "Photorealistic, cinematic lighting, high detail, shot on 35mm "
            "film. Scene: "
        ),
        "negative": "cartoon, illustration, line art, painting, low detail, blurry, abstract",
    },
}
DEFAULT_STYLE = "Money POV Cartoon (clean 2D, warm light)"

ANATOMY_POSITIVE = (
    "Correct, coherent anatomy: exactly one head, exactly one face, "
    "the correct number of limbs, symmetrical features, natural "
    "proportions. "
)


def compose_prompt(style_config, scene_text):
    """Final prompt sent to the image model. Most styles put the style text first. A style with
    "scene_first" puts the scene FIRST and the (short) style after it, so a long style description can
    never drown out what the picture is supposed to show."""
    if style_config.get("scene_first"):
        return scene_text.strip().rstrip(".") + ". " + style_config["style"] + " " + ANATOMY_POSITIVE
    return style_config["prompt"] + ANATOMY_POSITIVE + scene_text


# --------------------------------------------------------------------------
# Paths / manifest helpers
# --------------------------------------------------------------------------

def compute_run_id(manifest_path):
    try:
        with open(manifest_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except Exception:
        return "default_run"


def get_images_dir(manifest_path):
    run_id = compute_run_id(manifest_path)
    images_dir = os.path.join(RUNS_DIR, run_id, "scene_images")
    os.makedirs(images_dir, exist_ok=True)
    return images_dir


def _load_manifest_df(manifest_path):
    import pandas as pd

    try:
        df = pd.read_csv(manifest_path, encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(manifest_path)

    df.columns = df.columns.astype(str).str.strip().str.replace("\ufeff", "").str.lower()

    if "scene_id" not in df.columns:
        df["scene_id"] = list(range(1, len(df) + 1))
    if "prompt" not in df.columns:
        df["prompt"] = "stick figure drawing"

    fallback_series = pd.Series(range(1, len(df) + 1), index=df.index)
    df["scene_id"] = pd.to_numeric(df["scene_id"], errors="coerce").fillna(fallback_series).astype(int)

    return df


def get_resume_status(manifest_path):
    try:
        df = _load_manifest_df(manifest_path)
        images_dir = get_images_dir(manifest_path)
        total_images = len(df)
        done = 0
        for _, row in df.iterrows():
            try:
                scene_id = int(row["scene_id"])
            except Exception:
                continue
            if os.path.exists(os.path.join(images_dir, f"scene_{scene_id:03d}.png")):
                done += 1
        return {
            "images_dir": images_dir,
            "total_images": total_images,
            "done_images": done,
            "has_progress": done > 0,
        }
    except Exception:
        return {
            "images_dir": "",
            "total_images": 0,
            "done_images": 0,
            "has_progress": False,
        }


# --------------------------------------------------------------------------
# Adaptive pacing
# --------------------------------------------------------------------------

class AdaptiveRateLimiter:
    def __init__(self, floor_rpm=FLOOR_RPM, ceiling_rpm=CEILING_RPM, start_rpm=START_RPM,
                 successes_per_speedup=4):
        self.min_interval = 60.0 / ceiling_rpm
        self.max_interval = 60.0 / floor_rpm
        self.interval = 60.0 / start_rpm
        self._consecutive_successes = 0
        self._successes_per_speedup = successes_per_speedup

    def wait(self):
        time.sleep(self.interval)

    def record_success(self):
        self._consecutive_successes += 1
        if self._consecutive_successes >= self._successes_per_speedup:
            self._consecutive_successes = 0
            self.interval = max(self.min_interval, self.interval * 0.85)

    def record_rate_limit(self):
        self._consecutive_successes = 0
        self.interval = min(self.max_interval, self.interval * 1.8)

    @property
    def current_rpm(self):
        return round(60.0 / self.interval, 1)


# --------------------------------------------------------------------------
# Model selection / fallback
# --------------------------------------------------------------------------

class ModelState:
    def __init__(self, candidates):
        self.candidates = candidates
        self.index = 0

    def current(self):
        return self.candidates[self.index]

    def advance(self):
        if self.index < len(self.candidates) - 1:
            self.index += 1
            return True
        return False


def _classify_error(err_text):
    import re
    # Cloudflare appends a request id (a UUID such as 25b7c373-f773-4017-...). Numbers inside it used to be
    # mistaken for status codes ("4017" contains "401"), which turned a retired-model error into a fake
    # "credentials rejected" error. Strip UUIDs and match numbers as whole words only.
    lowered = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", " ", err_text.lower())
    num = lambda n: re.search(r"(?<![\w.-])" + n + r"(?![\w.-])", lowered) is not None
    # A retired or removed model: never an auth or quota problem. Switch model (or report it clearly).
    if "deprecated" in lowered or "no longer available" in lowered or "has been retired" in lowered or num("410") or num("5028"):
        return "model_unavailable"
    if any(tok in lowered for tok in ["authentication", "invalid token", "unauthorized"]) or num("10000") or num("401"):
        return "auth_error"
    if any(tok in lowered for tok in
           ["3030", "nsfw", "flagged", "inappropriate", "content policy", "safety filter"]):
        return "content_filtered"  # false positive on the PROMPT or image — fixable by rewording
    if any(tok in lowered for tok in
           ["neuron", "quota", "daily limit", "budget", "4006", "free allocation"]):
        return "quota_exhausted"  # account-wide — no point switching models, just park it
    if "429" in lowered or "too many requests" in lowered or "rate limit" in lowered:
        return "rate_limit"
    if any(tok in lowered for tok in
           ["3003", "3004", "not found", "no such model", "unsupported", "not available", "404",
            "5006", "must have required", "additional propert", "invalid input", "schema"]):
        return "model_unavailable"
    return "other"


class AuthenticationError(RuntimeError):
    pass


class ContentFilterError(RuntimeError):
    pass


def _is_blank_image(path):
    """True for a solid black (or nearly black) picture. Cloudflare's safety filter can hand back a black
    image instead of an error, and the app used to save it as if it were fine."""
    try:
        from PIL import Image, ImageStat
        with Image.open(path) as im:
            g = im.convert("L").resize((48, 48))
        st_ = ImageStat.Stat(g)
        return st_.mean[0] < 8 and g.getextrema()[1] < 40
    except Exception:
        return False


# Gentle replacements for words that commonly trip automated image filters.
_SOFTEN_MAP = [
    ("dead bodies", "sleeping figures"), ("dead body", "resting figure"), ("corpses", "resting figures"),
    ("corpse", "resting figure"), ("bodies", "figures"), ("body", "figure"),
    ("dead", "still"), ("dying", "weary"), ("death", "loss"), ("killed", "lost"), ("kill", "stop"),
    ("blood", "red cloth"), ("bleeding", "bandaged"), ("wounded", "bandaged"), ("wounds", "bandages"),
    ("wound", "bandage"), ("injured", "tired"), ("injury", "bandage"), ("hurt", "tired"),
    ("screaming", "calling out"), ("scream", "call out"), ("drowning", "struggling in rising water"),
    ("drowned", "swept away"), ("crushed", "buried under stones"), ("burning", "glowing"),
    ("burned", "scorched"), ("naked", "robed"), ("nude", "robed"), ("bare skin", "simple cloth"),
    ("skeleton", "old bones"), ("skull", "old relic"), ("horror", "worry"), ("terrified", "worried"),
    ("terror", "worry"), ("panic", "alarm"), ("violent", "powerful"), ("attack", "approach"),
    ("fight", "struggle"), ("weapon", "tool"), ("sword", "tool"), ("spear", "long pole"),
    ("fire", "glowing flames"), ("explosion", "huge cloud"), ("destroyed", "toppled"),
]


def _soften_prompt(prompt, level):
    """
    level 1: swap risky words for gentle ones.
    level 2: keep only the first sentence, softened, marked family-friendly.
    level 3: short neutral version built from the first few softened words.
    """
    import re
    text = prompt
    for bad, good in _SOFTEN_MAP:
        text = re.sub(rf"\b{re.escape(bad)}\b", good, text, flags=re.IGNORECASE)
    if level <= 1:
        return text
    first = re.split(r"(?<=[.!?])\s", text.strip())[0]
    if level == 2:
        return "Calm, gentle, family-friendly scene. " + first
    words = first.split()[:14]
    return "A peaceful, gentle, family-friendly scene: " + " ".join(words)


def _attempt_generate(account_id, api_token, model_name, prompt_text, negative_prompt, out_path):
    import requests

    url = f"{API_BASE}/{account_id}/ai/run/{model_name}"
    headers = {"Authorization": f"Bearer {api_token}"}

    if model_name == FLUX_MODEL:
        # Flux-schnell accepts only prompt / steps / seed — no negative
        # prompt, no width/height — and has a 2048-char prompt limit.
        payload = {
            "prompt": prompt_text[:FLUX_MAX_PROMPT_CHARS],
            "steps": FLUX_STEPS,
            "seed": random.randint(1, 2_147_483_647),   # fresh seed, so a retry gives a different picture
        }
    else:
        payload = {
            "prompt": prompt_text,
            "negative_prompt": negative_prompt,
            "width": IMAGE_WIDTH,
            "height": IMAGE_HEIGHT,
            "num_steps": NUM_STEPS,
            "guidance": 7.5,
            "seed": random.randint(1, 2_147_483_647),
        }

    response = requests.post(url, headers=headers, json=payload, timeout=120)

    # Flux returns JSON {"result": {"image": "<base64>"}, "success": true}
    # rather than raw image bytes.
    if "json" in response.headers.get("content-type", ""):
        try:
            body = response.json()
            b64 = (body.get("result") or {}).get("image") or body.get("image")
        except Exception:
            b64 = None
        if b64:
            import base64
            raw = base64.b64decode(b64)
            if len(raw) < MIN_VALID_IMAGE_BYTES:
                raise RuntimeError(f"response too small to be a real image ({len(raw)} bytes)")
            with open(out_path, "wb") as f:
                f.write(raw)
            return True

    content_type = response.headers.get("content-type", "")
    if content_type.startswith("image/"):
        if len(response.content) < MIN_VALID_IMAGE_BYTES:
            raise RuntimeError(f"response too small to be a real image ({len(response.content)} bytes)")
        with open(out_path, "wb") as f:
            f.write(response.content)
        return True

    # Not an image — this is Cloudflare's standard {"success": false, ...}
    # error envelope, or an unexpected response shape.
    raise RuntimeError(f"{response.status_code}: {response.text[:400]}")


def _generate_with_fallback(account_id, api_token, model_state, prompt_text, negative_prompt,
                             out_path, rate_limiter):
    last_err = None

    for _ in range(len(model_state.candidates)):
        model_name = model_state.current()

        for local_attempt in range(2):
            try:
                _attempt_generate(account_id, api_token, model_name, prompt_text, negative_prompt, out_path)
                if _is_blank_image(out_path):
                    try:
                        os.remove(out_path)
                    except Exception:
                        pass
                    raise ContentFilterError("a blank black picture came back (treated like a content-filter block)")
                rate_limiter.record_success()
                return
            except ContentFilterError:
                raise
            except Exception as e:
                err_text = str(e)
                kind = _classify_error(err_text)
                last_err = err_text

                if kind == "auth_error":
                    raise AuthenticationError(f"Cloudflare credentials were rejected: {err_text}")
                elif kind == "quota_exhausted":
                    # Account-wide daily budget is gone — retrying or
                    # switching models won't help until the next UTC reset.
                    raise RuntimeError(f"Daily Neuron quota exhausted: {err_text}")
                elif kind == "content_filtered":
                    raise ContentFilterError(err_text)
                elif kind == "model_unavailable":
                    break
                elif kind == "rate_limit":
                    rate_limiter.record_rate_limit()
                    if local_attempt == 0:
                        time.sleep(rate_limiter.interval)
                        continue
                    break
                else:
                    if local_attempt == 0:
                        time.sleep(3)
                        continue
                    break

        if _classify_error(last_err or "") == "model_unavailable":
            if not model_state.advance():
                break
        else:
            break

    raise RuntimeError(last_err or "Unknown image generation error")


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

class _AccountPool:
    """Ordered list of Cloudflare accounts, used strictly in sequence.
    Account 1 is used until its daily quota is gone, then account 2, and so on."""

    def __init__(self, accounts):
        self.accounts = list(accounts)          # [(label, account_id, token), ...]
        self.index = 0
        self.status = {a[0]: "ok" for a in self.accounts}
        self.detail = {}

    def current(self):
        return self.accounts[self.index] if self.index < len(self.accounts) else None

    def retire(self, reason, detail=""):
        """Mark the current account as unusable and move to the next one."""
        label = self.accounts[self.index][0]
        self.status[label] = reason
        self.detail[label] = detail[:260]
        self.index += 1
        return self.current()

    @property
    def exhausted(self):
        return self.index >= len(self.accounts)


def run_image_generation(manifest_path, api_key=None, progress_callback=None, style=DEFAULT_STYLE,
                          on_image_saved=None, account_id=None, accounts=None, should_stop=None):
    """
    Generates one image per manifest row via Cloudflare Workers AI.

    'api_key' is the Cloudflare API token (required — Workers AI has no
    anonymous tier). 'account_id' is your Cloudflare account ID (required).

    progress_callback(done_images, total_images, message)
    on_image_saved(scene_id, local_path) — called right after each image is
    written, before moving to the next scene.

    Returns (images_dir, zip_path, failed_scene_ids).
    """
    if not accounts:
        if not api_key:
            raise ValueError("Missing Cloudflare API token.")
        if not account_id:
            raise ValueError("Missing Cloudflare account ID.")
        accounts = [("Account 1", account_id, api_key)]
    pool = _AccountPool(accounts)
    last_error = {}
    softened = {}

    style_config = STYLE_PRESETS.get(style, STYLE_PRESETS[DEFAULT_STYLE])
    negative_prompt = style_config.get("negative", "") + ", " + UNIVERSAL_NEGATIVE

    df = _load_manifest_df(manifest_path)
    images_dir = get_images_dir(manifest_path)

    total_images = len(df)
    done_images = 0
    pending = []

    for _, row in df.iterrows():
        try:
            scene_id = int(row["scene_id"])
        except Exception:
            continue
        out_path = os.path.join(images_dir, f"scene_{scene_id:03d}.png")
        prompt = str(row["prompt"]) if row["prompt"] == row["prompt"] else "stick figure drawing"
        if os.path.exists(out_path):
            done_images += 1
        else:
            pending.append((scene_id, prompt, out_path))

    if progress_callback and done_images:
        progress_callback(done_images, total_images,
                           f"Resuming — {done_images}/{total_images} images already done.")

    model_state = ModelState(list(MODEL_CANDIDATES))
    rate_limiter = AdaptiveRateLimiter()
    last_model_reported = model_state.current()
    quota_exhausted = False

    if progress_callback and pending:
        progress_callback(done_images, total_images, f"Starting with model: {model_state.current()}")

    def _run_one(scene_id, prompt, out_path):
        nonlocal done_images, last_model_reported, quota_exhausted
        rate_limiter.wait()
        level = 0
        while True:
            if should_stop and should_stop():
                return False
            full_prompt = compose_prompt(style_config, _soften_prompt(prompt, level) if level else prompt)
            acct = pool.current()
            if acct is None:
                quota_exhausted = True
                return False
            label, acct_id, acct_token = acct
            try:
                _generate_with_fallback(acct_id, acct_token, model_state, full_prompt, negative_prompt,
                                         out_path, rate_limiter)
                done_images += 1
                if on_image_saved:
                    try:
                        on_image_saved(scene_id, out_path)
                    except Exception:
                        pass
                if level:
                    softened[scene_id] = level
                if progress_callback:
                    progress_callback(done_images, total_images,
                                       f"Scene {scene_id} done via {label}"
                                       + (f" (prompt reworded, level {level})" if level else "")
                                       + f" (~{rate_limiter.current_rpm} req/min).")
                if model_state.current() != last_model_reported:
                    last_model_reported = model_state.current()
                    if progress_callback:
                        progress_callback(done_images, total_images,
                                           f"Switched to fallback image model: {last_model_reported}")
                return True
            except AuthenticationError as e:
                nxt = pool.retire("credentials rejected", str(e))
                if progress_callback:
                    progress_callback(done_images, total_images,
                                       f"{label}: credentials rejected ({str(e)[:120]}). "
                                       + (f"Switching to {nxt[0]}." if nxt else "No more accounts."))
                if nxt is None:
                    raise
                continue  # retry THIS scene on the next account
            except ContentFilterError as e:
                level += 1
                if level > 3:
                    last_error[scene_id] = "blocked by Cloudflare's content filter even after 3 rewordings: " + str(e)[:200]
                    if progress_callback:
                        progress_callback(done_images, total_images,
                                           f"Scene {scene_id} still blocked after rewording, parked for retry.")
                    return False
                if progress_callback:
                    progress_callback(done_images, total_images,
                                       f"Scene {scene_id} blocked by content filter — retrying with a gentler "
                                       f"prompt (level {level}/3).")
                continue
            except Exception as e:
                if "daily neuron quota exhausted" in str(e).lower():
                    nxt = pool.retire("daily quota used up", str(e))
                    if progress_callback:
                        progress_callback(done_images, total_images,
                                           f"{label}: daily quota used up. "
                                           + (f"Switching to {nxt[0]} and retrying scene {scene_id}."
                                              if nxt else "All accounts are out of quota."))
                    continue  # same scene, next account
                last_error[scene_id] = str(e)[:300]
                if progress_callback:
                    progress_callback(done_images, total_images, f"Scene {scene_id} failed, parked for retry: {e}")
                return False

    failed = []
    for scene_id, prompt, out_path in pending:
        if should_stop and should_stop():
            failed.append((scene_id, prompt, out_path))
            continue
        if quota_exhausted:
            # No point burning through remaining scenes one-by-one once the
            # account-wide daily budget is confirmed gone — park the rest
            # immediately. They'll resume cleanly after the next UTC reset.
            failed.append((scene_id, prompt, out_path))
            continue
        if not _run_one(scene_id, prompt, out_path):
            failed.append((scene_id, prompt, out_path))

    if quota_exhausted and progress_callback:
        progress_callback(done_images, total_images,
                           f"All {len(pool.accounts)} Cloudflare account(s) are out of daily quota — remaining scenes "
                           "parked. Quotas reset at 00:00 UTC (05:00 Pakistan); come back and click Resume.")

    round_num = 1
    while failed and round_num <= RETRY_ROUNDS and not quota_exhausted and not (should_stop and should_stop()):
        if progress_callback:
            progress_callback(done_images, total_images,
                               f"Retry round {round_num}/{RETRY_ROUNDS} — {len(failed)} scene(s) remaining.")
        still_failed = []
        time.sleep(min(10 * round_num, 40))  # let transient problems clear before retrying
        for scene_id, prompt, out_path in failed:
            if quota_exhausted:
                still_failed.append((scene_id, prompt, out_path))
                continue
            if not _run_one(scene_id, prompt, out_path):
                still_failed.append((scene_id, prompt, out_path))
        failed = still_failed
        round_num += 1

    failed_scene_ids = [f[0] for f in failed]
    if progress_callback:
        for label, state in pool.status.items():
            msg = f"[{label}] {state}"
            if pool.detail.get(label):
                msg += f" — Cloudflare said: {pool.detail[label]}"
            progress_callback(done_images, total_images, msg)
    if softened:
        try:
            with open(os.path.join(os.path.dirname(images_dir), "reworded_scenes.json"), "w") as f:
                json.dump(softened, f)
        except Exception:
            pass
        if progress_callback:
            progress_callback(done_images, total_images,
                               f"{len(softened)} scene(s) needed a reworded prompt to pass the filter: "
                               f"{sorted(softened)} — worth a quick look in the gallery.")
    if failed_scene_ids and not quota_exhausted and progress_callback:
        for sid in failed_scene_ids[:10]:
            progress_callback(done_images, total_images,
                               f"Scene {sid} could not be generated after {RETRY_ROUNDS} retry rounds. "
                               f"Reason: {last_error.get(sid, 'unknown')}")

    run_dir = os.path.dirname(images_dir)
    if failed_scene_ids:
        try:
            with open(os.path.join(run_dir, "failed_scenes.json"), "w") as f:
                json.dump(failed_scene_ids, f)
        except Exception:
            pass

    zip_base = os.path.join(run_dir, "scene_images_batch")
    zip_path = shutil.make_archive(zip_base, "zip", images_dir)

    return images_dir, zip_path, failed_scene_ids
