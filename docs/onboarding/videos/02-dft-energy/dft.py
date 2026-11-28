"""HAAG onboarding lesson 2: DFT energy calculation. Build with beats_dft.json."""

from lib import *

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

CHAPTERS = ("The 3-piece problem", "SMILES to 3D", "Inside DFT", "The combined pair")
CUES = (
    (0, "Three DFT runs give the binding energy for ML"),
    (0, "We want the lowest-energy 3D shape at rest"),
    (1, "SMILES encodes connectivity only, not 3D coordinates"),
    (1, "Adsorbent example: CTAB as a SMILES string"),
    (1, "obabel turns SMILES into BFGS step 0"),
    (2, "Inner SCF loop: electron density gives atomic forces"),
    (2, "Outer BFGS loop: relax geometry until forces ≈ 0"),
    (2, "Steps 1 & 2 relax each isolated molecule"),
    (3, "Overlapping electron clouds make Step 3 harder"),
    (3, "Next: setting up and checking runs in practice"),
)


def label(text, size=32, color=PALE, weight=NORMAL, width=13, font=HAND_FONT):
    result = Text(text, font_size=size, color=color, weight=weight, font=font, line_spacing=1.05)
    if result.width > width:
        result.scale_to_fit_width(width)
    return result


def panel(w, h, stroke=EDGE):
    return RoundedRectangle(width=w, height=h, corner_radius=0.18,
                            stroke_color=stroke, stroke_width=1.6,
                            fill_color=PANEL, fill_opacity=1)


def stack(*items, gap=0.18):
    return VGroup(*items).arrange(DOWN, buff=gap)


def text_card(title, description, center, color=AQUA, w=5.4, h=2.45, desc_font=HAND_FONT):
    background = panel(w, h)
    words = stack(label(title, 36, color, BOLD, w - 0.65),
                  label(description, 24, PALE, width=w - 0.65, font=desc_font))
    return VGroup(background, words).move_to(center)


def box_node(text, center, color=AQUA, w=3.4, h=1.3, font=HAND_FONT, size=26):
    box = panel(w, h, stroke=color)
    txt = label(text, size, PALE, BOLD, w - 0.4, font=font)
    return VGroup(box, txt).move_to(center)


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


def energy_well():
    curve = ParametricFunction(
        lambda t: [t, 0.28 * (t ** 2) - 1.35, 0],
        t_range=[-3.1, 3.1], color=AQUA, stroke_width=4,
    )
    high_dot = Dot(radius=0.12, color=WARNING).move_to([-2.3, 0.28 * (2.3 ** 2) - 1.35, 0])
    low_dot = Dot(radius=0.12, color=GOLD).move_to([0, -1.35, 0])
    high_lbl = label("Unrelaxed guess\n(forces ≠ 0)", 22, WARNING).next_to(high_dot, LEFT, buff=0.22)
    low_lbl = label("At rest (F ≈ 0)\nLowest energy", 22, GOLD, BOLD).next_to(low_dot, DOWN, buff=0.2)
    arrow = CurvedArrow(high_dot.get_center() + [0.15, -0.05, 0],
                        low_dot.get_center() + [-0.18, 0.15, 0],
                        angle=0.35, color=GOLD, stroke_width=3)
    return VGroup(curve, high_dot, low_dot, high_lbl, low_lbl, arrow).move_to([0, -0.1, 0])


def content(beat):
    # Chapter 0 — The 3-piece problem
    if beat == 0:
        row = VGroup(
            box_node("E(TFA)", [-4.2, 0.55, 0], AQUA, w=2.9, h=1.15, font=TECH_FONT),
            box_node("E(adsorbent)", [0, 0.55, 0], GOLD, w=3.3, h=1.15, font=TECH_FONT),
            box_node("E(pair)", [4.2, 0.55, 0], PALE, w=2.9, h=1.15, font=TECH_FONT),
        )
        bottom = box_node("Binding energy  →  ML dataset", [0, -1.2, 0], AQUA, w=8.2, h=1.2)
        arrows = VGroup(
            Arrow([-4.2, -0.1, 0], [-2.0, -0.55, 0], color=MUTED, buff=0.1),
            Arrow([0, -0.1, 0], [0, -0.55, 0], color=MUTED, buff=0.1),
            Arrow([4.2, -0.1, 0], [2.0, -0.55, 0], color=MUTED, buff=0.1),
        )
        return VGroup(label("How is each energy calculated?", 44, PALE, BOLD).move_to([0, 1.85, 0]),
                      row, arrows, bottom)

    if beat == 1:
        return VGroup(label("Finding the lowest-energy 3D shape", 42, PALE, BOLD).move_to([0, 1.85, 0]),
                      energy_well())

    # Chapter 1 — SMILES to 3D
    if beat == 2:
        header = label("SMILES = connectivity only (no 3D coordinates)", 34, GOLD, BOLD).move_to([0, 1.75, 0])
        smiles_box = box_node("TFA:  FC(F)(F)C(=O)O", [0, 0.55, 0], AQUA, w=7.4, h=1.1, font=TECH_FONT, size=30)
        parts = VGroup(
            text_card("F", "Fluorine atom", [-4.0, -1.35, 0], AQUA, w=3.2, h=1.8),
            text_card("C(F)(F)", "Carbon + 2 more F", [0, -1.35, 0], GOLD, w=3.5, h=1.8),
            text_card("C(=O)O", "Acid group", [4.0, -1.35, 0], PALE, w=3.2, h=1.8),
        )
        return VGroup(header, smiles_box, parts)

    if beat == 3:
        return stack(
            label("Adsorbent example: CTAB", 46, PALE, BOLD),
            box_node("CCCCCCCCCCCCCCCC[N+](C)(C)C", [0, 0, 0], GOLD, w=10.6, h=1.25, font=TECH_FONT, size=27),
            label("16-carbon chain + positively charged nitrogen with 3 methyl groups", 25, MUTED),
            gap=0.42,
        )

    if beat == 4:
        a = box_node("SMILES\n(1D text)", [-4.3, 0, 0], AQUA, w=3.1, h=1.55)
        b = box_node("obabel\n(chemistry rules)", [0, 0, 0], GOLD, w=3.5, h=1.55)
        c = box_node("3D guess\n(BFGS step 0)", [4.3, 0, 0], PALE, w=3.2, h=1.55)
        ar1 = Arrow(a.get_right(), b.get_left(), color=GOLD, buff=0.14)
        ar2 = Arrow(b.get_right(), c.get_left(), color=GOLD, buff=0.14)
        return VGroup(label("From text connectivity to a 3D starting guess", 38, PALE, BOLD).move_to([0, 1.8, 0]),
                      a, b, c, ar1, ar2)

    # Chapter 2 — Inside DFT
    if beat == 5:
        title = label("Inner SCF loop (fixed atom positions)", 38, AQUA, BOLD).move_to([0, 1.85, 0])
        n1 = box_node("Atom positions", [-4.3, 0.1, 0], PALE, w=3.2, h=1.35)
        n2 = box_node("Electron density\n(SCF)", [0, 0.1, 0], AQUA, w=3.4, h=1.35)
        n3 = box_node("Forces on\neach atom", [4.3, 0.1, 0], GOLD, w=3.2, h=1.35)
        ar1 = Arrow(n1.get_right(), n2.get_left(), color=AQUA, buff=0.14)
        ar2 = Arrow(n2.get_right(), n3.get_left(), color=GOLD, buff=0.14)
        note = label("Forces are a direct consequence of the electron density", 25, MUTED).move_to([0, -1.45, 0])
        return VGroup(title, n1, n2, n3, ar1, ar2, note)

    if beat == 6:
        title = label("Outer BFGS loop (geometry relaxation)", 38, GOLD, BOLD).move_to([0, 1.85, 0])
        steps = VGroup(
            box_node("1. Read forces", [-4.4, 0.35, 0], AQUA, w=3.3, h=1.15, size=24),
            box_node("2. Update positions", [0, 0.35, 0], GOLD, w=3.5, h=1.15, size=24),
            box_node("3. Re-run SCF", [4.4, 0.35, 0], PALE, w=3.3, h=1.15, size=24),
        )
        a1 = Arrow(steps[0].get_right(), steps[1].get_left(), color=GOLD, buff=0.12)
        a2 = Arrow(steps[1].get_right(), steps[2].get_left(), color=GOLD, buff=0.12)
        loop_back = box_node("4. Learn curvature & repeat until forces ≈ 0", [0, -1.3, 0], GOLD, w=9.2, h=1.15, size=25)
        return VGroup(title, steps, a1, a2, loop_back)

    if beat == 7:
        return VGroup(
            label("Solo runs: relaxed total energies", 40, PALE, BOLD).move_to([0, 1.7, 0]),
            text_card("Step 1: E(TFA)", "TFA settles to its own lowest-energy shape", [-3.1, -0.35, 0], AQUA),
            text_card("Step 2: E(adsorbent)", "Adsorbent settles to its own lowest-energy shape", [3.1, -0.35, 0], GOLD),
        )

    # Chapter 3 — The combined pair
    if beat == 8:
        c1 = Circle(radius=1.35, color=AQUA, fill_color=AQUA, fill_opacity=0.18, stroke_width=3).move_to([-0.85, 0.15, 0])
        c2 = Circle(radius=1.35, color=GOLD, fill_color=GOLD, fill_opacity=0.18, stroke_width=3).move_to([0.85, 0.15, 0])
        l1 = label("TFA cloud", 24, AQUA, BOLD).move_to([-2.9, 0.15, 0])
        l2 = label("Adsorbent cloud", 24, GOLD, BOLD).move_to([3.1, 0.15, 0])
        mid = label("Overlap =\nbinding physics", 22, PALE, BOLD).move_to([0, 0.15, 0])
        note = label("Harder SCF convergence & orientation matters", 27, WARNING, BOLD).move_to([0, -1.75, 0])
        return VGroup(label("Step 3: The combined pair", 42, PALE, BOLD).move_to([0, 1.95, 0]),
                      c1, c2, l1, l2, mid, note)

    return stack(
        label("The DFT Energy Engine", 50, PALE, BOLD),
        label("SMILES  →  obabel  →  SCF + BFGS  →  E(pair) − E(ads) − E(TFA)", 28, GOLD, font=TECH_FONT),
        label("Predicts complex binding energy with a machine learning model", 28, AQUA),
        label("Next: setting up and checking Quantum ESPRESSO runs in practice", 23, MUTED),
        gap=0.38,
    )


class DFTEnergyExplainer(VoiceScene):
    TAG = "dft"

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
