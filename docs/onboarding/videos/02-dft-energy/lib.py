"""Shared helpers for 3Blue1Brown-style explainer videos (Manim Community).

Copy this file next to your scene file and `from lib import *`.
Orientation is chosen with the ORIENT env var:  ORIENT=wide (1920x1080, default)  |  ORIENT=reel (1080x1920)
"""
import os

import numpy as np
from manim import *

ORIENT = os.environ.get("ORIENT", "wide")
if ORIENT == "reel":
    config.pixel_width, config.pixel_height = 1080, 1920
    config.frame_width, config.frame_height = 9, 16
    TITLE_Y, CAP_Y = 6.3, -7.6
else:
    config.pixel_width, config.pixel_height = 1920, 1080
    config.frame_width, config.frame_height = 16, 9
    TITLE_Y, CAP_Y = 3.8, -4.15
config.frame_rate = 30
config.background_color = "#0b1117"

# ---- palette: ONE color per concept, reused in every scene --------------------
BG = "#0b1117"
BLUE = "#5aa2ff"    # inputs / data
ORANGE = "#ff9a3c"  # weights / parameters / "hot" path
PURPLE = "#b58cff"  # negative / secondary signal
GREEN = "#2fa36b"   # outputs / results
TEAL = "#2ec4b6"    # processing units
GOLD = "#e8b93c"    # memory / state / attention
GREY = "#8b949e"    # labels, captions, inactive
WHITE_ = "#e6edf3"


# ---- text style ------------------------------------------------------------------
# "font": normal Text (uses Text's default font, e.g. Ink Free).
# "pen":  single-stroke Hershey script; each letter is a real pen path, so Create/Write
#         traces it like handwriting. Set from a scene with  `import lib; lib.TEXT_STYLE = "pen"`.
TEXT_STYLE = "font"
PEN_FONT = "scripts"
_pen_cache = {}


def _pen_font():
    if PEN_FONT not in _pen_cache:
        from HersheyFonts import HersheyFonts
        f = HersheyFonts()
        f.load_default_font(PEN_FONT)
        f.normalize_rendering(1.0)
        _pen_cache[PEN_FONT] = f
    return _pen_cache[PEN_FONT]


def PenText(text, font_size=30, color=WHITE, stroke_width=None):
    """Single-stroke handwritten text, sized to match Text(text, font_size) line height.

    One VMobject per line with every stroke as its own sub-path, in writing order, so
    Create() draws it letter by letter, stroke by stroke, like a pen.
    """
    f = _pen_font()
    unit = Text("Hg", font_size=font_size).height * 0.95   # target height of a full line
    lines = VGroup()
    for line in text.split("\n"):
        vm = VMobject(stroke_color=color, stroke_width=stroke_width or max(1.6, font_size / 14))
        for stroke in f.strokes_for_text(line):
            pts = [np.array([x * unit, y * unit, 0.0]) for x, y in stroke]
            if len(pts) < 2:
                continue
            vm.start_new_path(pts[0])
            vm.add_points_as_corners(pts[1:])
        vm.set_fill(opacity=0)
        lines.add(vm)
    lines.arrange(DOWN, buff=unit * 0.35)
    lines.is_pen = True
    return lines


def Handwrite(mob, **kw):
    """Draw a mobject like a pen: pen text is traced stroke by stroke in writing order,
    groups draw their parts together, anything else uses Write (outline, then fill)."""
    if getattr(mob, "is_pen", False):
        return Succession(*[Create(line, rate_func=linear) for line in mob], **kw)
    if isinstance(mob, VGroup) and any(getattr(m, "is_pen", False) for m in mob.submobjects):
        return AnimationGroup(*[Handwrite(m) for m in mob.submobjects], **kw)
    return Write(mob, **kw)


def make_text(text, font_size=30, color=WHITE):
    return PenText(text, font_size, color) if TEXT_STYLE == "pen" else Text(text, font_size=font_size, color=color)


def R(x, y):
    """Scene-unit point as a 3-vector."""
    return np.array([x, y, 0.0])


def wire(pts, color, w=3, tip=True, tf=R):
    """Polyline with optional arrow tip. `g.path` is the raw VMobject (use for MoveAlongPath)."""
    path = VMobject(color=color, stroke_width=w).set_points_as_corners([tf(*p) for p in pts])
    g = VGroup(path)
    if tip:
        d = tf(*pts[-1]) - tf(*pts[-2])
        ang = np.arctan2(d[1], d[0])
        t = Triangle(color=color, stroke_width=0).set_fill(color, 1).scale(0.09)
        t.rotate(ang - PI / 2).move_to(tf(*pts[-1]) - 0.02 * d / np.linalg.norm(d))
        g.add(t)
    g.path = path
    return g


def box(label, color, pos, w=1.8, h=1.0, font=None):
    """Rounded rectangle with a label. `label` is plain text (Text) unless font is None and it looks like TeX."""
    b = RoundedRectangle(corner_radius=0.15, width=w, height=h, color=color, stroke_width=3).set_fill(color, 0.14)
    b.move_to(pos)
    t = make_text(label, font or 26, color) if not label.startswith("$") else MathTex(label.strip("$"), color=color)
    t.move_to(b)
    return VGroup(b, t)


def node(label, color=BLUE, pos=ORIGIN, r=0.36):
    c = Circle(radius=r, color=color, stroke_width=2.5).set_fill(color, 0.18).move_to(pos)
    return VGroup(c, MathTex(label, color=WHITE_).scale(0.6).move_to(c))


def op(sym, color, pos):
    """Opaque operator circle (hides wires passing behind it): sym like r"\\times" or "+"."""
    c = Circle(radius=0.26, color=color, stroke_width=2.5).set_fill(BG, 1).move_to(pos)
    return VGroup(c, MathTex(sym, color=color).scale(0.6).move_to(c))


def small(tex, color, pos, scale=0.55):
    return MathTex(tex, color=color).scale(scale).move_to(pos)


def title(tex, color_map=None, scale=1.2):
    """Top-of-frame equation. NEVER put a color_map key that splits a {...} group (e.g. "c_" for c_{t-1})."""
    return MathTex(tex, tex_to_color_map=color_map or {}).scale(scale).move_to(R(0, TITLE_Y))


class ExplainerScene(Scene):
    """Base scene: one title slot (top), one caption slot (bottom), travelling-dot pulses.

    Set HANDWRITE = True on a subclass to write titles and captions stroke by stroke
    (old one fades out first, new one is drawn) instead of morphing them.
    """

    HANDWRITE = False

    def pulse(self, pts, color, rt=1.2):
        d = Dot(color=color, radius=0.12).move_to(R(*pts[0]))
        d.set_z_index(10)
        self.add(d)
        path = VMobject().set_points_as_corners([R(*p) for p in pts])
        self.play(MoveAlongPath(d, path), run_time=rt, rate_func=linear)
        self.play(FadeOut(d), run_time=0.15)

    def caption(self, old, text, rt=0.5):
        new = make_text(text, 30 if ORIENT == "wide" else 26, GREY).move_to(R(0, CAP_Y))
        if self.HANDWRITE:
            if old is not None:
                self.play(FadeOut(old), run_time=0.2)
            self.play(Handwrite(new), run_time=max(rt, 0.6))
        else:
            self.play(FadeIn(new) if old is None else ReplacementTransform(old, new), run_time=rt)
        return new

    def swap_title(self, old, new, rt=0.8, *extra):
        """Morph one title equation into the next while other animations run."""
        if self.HANDWRITE:
            self.play(FadeOut(old), *extra, run_time=0.25)
            self.play(Handwrite(new), run_time=rt)
        else:
            self.play(ReplacementTransform(old, new), *extra, run_time=rt)
        return new


# ---- voice-first sync --------------------------------------------------------------
class VoiceScene(ExplainerScene):
    """Scene timed to measured narration. Set TAG = "<tag>" on the subclass.

    Reads durations_<TAG>.json (written by tts.py). Animate a beat, then call
    self.hold(i): it waits until the narration for beats 0..i has finished, and prints
    "WARN beat i animations overrun narration" when the animations ran too long.
    End the scene with self.finish() so the video ends with the audio.
    """

    TAG = ""
    FALLBACK_BEAT = 6.0

    def setup(self):
        import json
        from pathlib import Path
        f = Path.cwd() / (f"durations_{self.TAG}.json" if self.TAG else "durations.json")
        self.DURATIONS = json.loads(f.read_text()) if f.exists() else None

    def beat_end(self, beat):
        if self.DURATIONS is None:
            return (beat + 1) * self.FALLBACK_BEAT
        return sum(self.DURATIONS[: beat + 1])

    def hold(self, beat):
        left = self.beat_end(beat) - self.renderer.time
        if left > 0.02:
            self.wait(left)
        elif left < -0.1:
            print(f"WARN beat {beat} animations overrun narration by {-left:.2f}s")

    def finish(self, fade=0.8):
        """Fade everything out so it ends exactly with the last beat."""
        last = len(self.DURATIONS) - 1 if self.DURATIONS else 0
        left = self.beat_end(last) - self.renderer.time - fade
        if left > 0.02:
            self.wait(left)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=fade)


# ---- showing code -----------------------------------------------------------------
def code_block(src, pos=None, max_w=8.0, max_h=6.0, style="monokai", size=26):
    """Syntax-highlighted editor window. Parts: .background, .line_numbers,
    .code_lines (one entry per source line, one glyph per char; spaces are NOT glyphs).
    Keep lines short (<= ~45 chars) or the text shrinks to unreadable."""
    c = Code(code_string=src, language="python", background="window", formatter_style=style,
             paragraph_config={"font": "Menlo", "font_size": size})
    if c.width > max_w:
        c.scale_to_fit_width(max_w)
    if c.height > max_h:
        c.scale_to_fit_height(max_h)
    return c.move_to(pos if pos is not None else R(-3.7, 0.2))


class CodeMixin:
    """Use as  class MyScene(CodeMixin, VoiceScene).  Code on the left, effect on the right."""

    def show_window(self, code, old=None, rt=0.6):
        """Empty editor window (background + line numbers); type/reveal lines after."""
        anims = [FadeIn(code.background), FadeIn(code.line_numbers)]
        if old is not None:
            anims.append(FadeOut(old))
        self.play(*anims, run_time=rt)

    def type_lines(self, code, idxs, rt):
        """Type lines char by char (good for 1-3 short lines)."""
        chars = [ch for i in idxs for ch in code.code_lines[i]]
        self.play(LaggedStart(*[FadeIn(ch, run_time=0.05) for ch in chars], lag_ratio=1), run_time=rt)

    def reveal_lines(self, code, idxs, rt):
        """Lines slide in one after another (faster; use for long blocks)."""
        self.play(LaggedStart(*[FadeIn(code.code_lines[i], shift=RIGHT * 0.15) for i in idxs],
                              lag_ratio=0.25), run_time=rt)

    def bar_for(self, code, i, color=GOLD):
        """Highlight bar for line i: light tint + solid edge mark. z_index 5 keeps it above the window."""
        line, bg = code.code_lines[i], code.background
        y, h = line.get_center()[1], max(line.height, 0.28) + 0.12
        tint = Rectangle(width=bg.width - 0.2, height=h, stroke_width=0).set_fill(color, 0.16) \
            .move_to([bg.get_center()[0], y, 0])
        edge = Rectangle(width=0.07, height=h, stroke_width=0).set_fill(color, 1) \
            .move_to([bg.get_left()[0] + 0.12, y, 0])
        return VGroup(tint, edge).set_z_index(5)

    def highlight(self, code, i, bar=None, rt=0.4):
        """Move (or create) the highlight bar to line i. Returns the bar to pass back next time."""
        new = self.bar_for(code, i)
        if bar is None:
            self.play(FadeIn(new), run_time=rt)
            return new
        self.play(Transform(bar, new), run_time=rt)
        return bar
