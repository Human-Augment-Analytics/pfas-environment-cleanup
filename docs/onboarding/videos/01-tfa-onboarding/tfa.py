"""HAAG onboarding lesson. Build from this directory with beats_tfa.json."""

from pathlib import Path

from PIL import Image

from lib import *

ASSETS = Path(__file__).resolve().parent / "assets"
NAVY = "#081b2c"
PANEL = "#123147"
EDGE = "#33566e"
GOLD = "#d5c58a"
AQUA = "#72d2dd"
PALE = "#edf4f6"
MUTED = "#aac2d1"
WARNING = "#ffad96"

config.background_color = NAVY
HAND_FONT = "Ink Free"
TECH_FONT = "DejaVu Sans"
Text.set_default(font=HAND_FONT)

CHAPTERS = ("PFAS & TFA", "Read the molecule", "TFA in water", "Our experiment")
CUES = (
    (0, "PFAS are persistent, harmful forever chemicals"),
    (0, "Meet TFA: our consistent reference molecule"),
    (0, "Adsorption: one reference, many candidates"),
    (1, "Three fluorines, and a SMILES string"),
    (1, "The acid group, and loss of a proton"),
    (2, "Persistent and mobile describe different properties"),
    (2, "The surrounding water matters for capture"),
    (3, "Pair them, then simulate in Quantum ESPRESSO"),
    (3, "Calculate the three systems separately"),
    (3, "Binding energy ranks candidates and trains ML/NN models"),
    (3, "Next question: how do we calculate each energy?"),
)


def label(text, size=32, color=PALE, weight=NORMAL, width=13, font=HAND_FONT):
    result = Text(text, font_size=size, color=color, weight=weight, font=font, line_spacing=1.05)
    if result.width > width:
        result.scale_to_fit_width(width)
    return result


def panel(w, h):
    return RoundedRectangle(width=w, height=h, corner_radius=0.18,
                            stroke_color=EDGE, stroke_width=1.6,
                            fill_color=PANEL, fill_opacity=1)


def stack(*items, gap=0.18):
    return VGroup(*items).arrange(DOWN, buff=gap)


def text_card(title, description, center, color=AQUA, w=5.4, h=2.45, desc_font=HAND_FONT):
    background = panel(w, h)
    words = stack(label(title, 38, color, BOLD, w-0.65),
                  label(description, 25, PALE, width=w-0.65, font=desc_font))
    return VGroup(background, words).move_to(center)


def molecule(name):
    # Both PubChem diagrams use a centered 400 × 400 canvas.
    with Image.open(ASSETS / f"{name}.png") as original:
        pixels = np.array(original.convert("RGBA").crop((95, 95, 305, 305)))
    image = ImageMobject(pixels).scale_to_fit_width(3.15)
    frame = RoundedRectangle(width=3.34, height=3.34, corner_radius=0.13,
                             stroke_color=EDGE, stroke_width=1.5,
                             fill_color="#f2f2f2", fill_opacity=1)
    return Group(frame, image)


def molecule_card(name, title, formula, center, color=AQUA):
    visual = molecule(name)
    labels = stack(label(title, 27, PALE, BOLD, 4.6), label(formula, 28, color, font=TECH_FONT), gap=0.08)
    return Group(visual, labels).arrange(DOWN, buff=0.21).move_to(center)


def surface():
    slab = RoundedRectangle(width=4.5, height=0.55, corner_radius=0.11,
                            stroke_color=GOLD, stroke_width=1.6,
                            fill_color="#534a2e", fill_opacity=1)
    sites = VGroup(*[
        Dot(radius=0.055, color=GOLD).move_to(slab.get_top() + RIGHT * x)
        for x in (-1.65, -1.1, -0.55, 0, 0.55, 1.1, 1.65)
    ])
    return VGroup(slab, sites)


def target_chip():
    tile = panel(1.35, 0.56)
    tile.set_stroke(AQUA, width=2)
    return VGroup(tile, label("TFA", 26, AQUA, BOLD))


def pairing():
    board = surface().move_to([0, -0.65, 0])
    chip = target_chip().move_to([0, 0.7, 0])
    direction = Arrow(chip.get_bottom(), board.get_top(),
                      color=AQUA, buff=0.12, stroke_width=3)
    note = label("Candidate adsorbent", 29, GOLD, BOLD).next_to(board, DOWN, buff=0.26)
    return VGroup(board, chip, direction, note)


def droplets():
    dots = VGroup(*[Dot(radius=0.07, color=AQUA).move_to([x, y, 0])
                    for x, y in [(-1.2, 0.15), (-0.4, 0.51), (0.45, 0.24), (1.35, -0.01)]])
    wave = ParametricFunction(lambda t: [t, 0.17 * np.sin(3 * t) - 0.57, 0],
                              t_range=[-1.7, 1.7], color=AQUA, stroke_width=4)
    return VGroup(wave, dots)


def timeline(chapter):
    parts = VGroup()
    for i, name in enumerate(CHAPTERS):
        color = GOLD if i == chapter else MUTED
        rule = Line(LEFT * 1.18, RIGHT * 1.18, color=color,
                    stroke_width=3.5 if i == chapter else 1.5)
        parts.add(stack(label(name, 19, color, BOLD if i == chapter else NORMAL), rule, gap=0.12))
    return parts.arrange(RIGHT, buff=0.34).move_to([0, 3.34, 0])


def footer(cue):
    rule = Line(LEFT * 7.0, RIGHT * 7.0, color=EDGE, stroke_width=1)
    return stack(rule, label(cue, 24, MUTED), gap=0.19).move_to([0, -3.88, 0])


def source_credits():
    return stack(
        label("From molecule to measurement", 51, PALE, BOLD),
        label("PFAS  ·  TFA  ·  Binding energy  ·  ML / NN dataset", 30, GOLD),
        label("Sources", 23, AQUA, BOLD),
        label("PubChem CIDs 6422 and 84468  ·  German Environment Agency", 21, MUTED),
        gap=0.32,
    )


def content(beat):
    # Chapter 0 — PFAS & TFA
    if beat == 0:
        return VGroup(
            label("PFAS: Forever Chemicals", 46, PALE, BOLD).move_to([0, 1.55, 0]),
            text_card("Persistent", "Strong C–F bonds resist breaking down", [-3.0, -0.45, 0], AQUA),
            text_card("Harmful", "Accumulate in water & living systems", [3.0, -0.45, 0], WARNING),
        )
    if beat == 1:
        words = stack(label("Why TFA?", 64, PALE, BOLD),
                      label("Our reference PFAS molecule", 31, GOLD), gap=0.28)
        return Group(words.move_to([-2.65, 0.05, 0]),
                     molecule_card("tfa", "Trifluoroacetic acid", "CF₃COOH", [4.1, -0.1, 0]))
    if beat == 2:
        return VGroup(pairing(),
                      label("Adsorption", 45, PALE, BOLD).move_to([0, 1.7, 0]))
    # Chapter 1 — Read the molecule
    if beat == 3:
        acid = molecule_card("tfa", "Neutral TFA", "CF₃COOH", [-3.5, -0.15, 0])
        image = acid[0][1]
        pixel = image.width / 210
        focus = Ellipse(width=112 * pixel, height=124 * pixel, color="#007789", stroke_width=4)
        focus.move_to(image.get_center() + RIGHT * (148 - 200) * pixel + UP * (200 - 213) * pixel)
        card = VGroup(
            text_card("CF₃ group", "One carbon bonded to three fluorines", [2.8, 0.75, 0], w=5.4, h=1.95),
            text_card("SMILES", "OC(=O)C(F)(F)F", [2.8, -1.45, 0], GOLD, w=5.4, h=1.7, desc_font=TECH_FONT),
        )
        return Group(acid, focus, card)
    if beat == 4:
        acid = molecule_card("tfa", "Neutral acid", "CF₃COOH", [-3.65, -0.15, 0])
        center = stack(label("Loss of H⁺", 25, GOLD, BOLD, font=TECH_FONT),
                       Arrow(LEFT * 0.9, RIGHT * 0.9, buff=0, color=GOLD), gap=0.18)
        return Group(acid, center,
                     molecule_card("trifluoroacetate", "Trifluoroacetate", "CF₃COO⁻", [3.65, -0.15, 0]))
    # Chapter 2 — TFA in water
    if beat == 5:
        return VGroup(text_card("Persistent", "Resists breaking down in the environment", [-3.0, 0, 0]),
                      text_card("Mobile", "Moves readily with water", [3.0, 0, 0], GOLD))
    if beat == 6:
        diagram = VGroup(droplets().move_to([-3.5, 0, 0]), pairing().move_to([3.5, 0, 0]),
                         Arrow(LEFT * 1.5, RIGHT * 0.8, color=GOLD, buff=0.2))
        return VGroup(diagram, label("From water to a material surface", 43, PALE, BOLD).move_to([0, 1.8, 0]))
    # Chapter 3 — Our experiment
    if beat == 7:
        return VGroup(pairing(),
                      label("Simulate the pair in Quantum ESPRESSO", 36, PALE, BOLD, 11.5).move_to([0, 1.72, 0]))
    if beat == 8:
        return VGroup(*[
            text_card(t, d, [(i-1)*4.28, 0, 0], c, w=3.9)
            for i, (t, d, c) in enumerate((
                ("Isolated TFA", "Energy of the PFAS", AQUA),
                ("Isolated adsorbent", "Energy of the candidate", GOLD),
                ("Combined pair", "Energy of the complex", PALE),
            ))
        ])
    if beat == 9:
        return stack(
            label("Binding energy", 47, PALE, BOLD),
            label("E(pair) − E(adsorbent) − E(TFA)", 34, GOLD, font=TECH_FONT),
            label("Negative = favorable  ·  Collected across pairs to train ML / NN models", 24, AQUA),
            gap=0.35,
        )
    return source_credits()


class TFAExplainer(VoiceScene):
    TAG = "tfa"

    def construct(self):
        masthead = label("HAAG  /  PFAS ADSORBENT SEARCH", 21, GOLD, BOLD)
        masthead.to_edge(UP, buff=0.27).to_edge(LEFT, buff=0.55)
        self.add(masthead)
        previous = chapter_bar = cue = None
        active_chapter = None
        for i, (chapter, caption) in enumerate(CUES):
            animations = []
            if previous is not None:
                animations += [FadeOut(previous), FadeOut(cue)]
            if chapter != active_chapter:
                if chapter_bar is not None:
                    animations.append(FadeOut(chapter_bar))
                chapter_bar = timeline(chapter)
                animations.append(FadeIn(chapter_bar))
                active_chapter = chapter
            previous = content(i)
            cue = footer(caption)
            animations += [FadeIn(previous, shift=UP * 0.09), FadeIn(cue)]
            self.play(*animations, run_time=0.52)
            if i < len(CUES) - 1:
                self.hold(i)
        self.finish()
