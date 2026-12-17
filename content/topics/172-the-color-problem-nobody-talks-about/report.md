# 172 — The Color Problem Nobody Talks About

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The reason your default colors are bad, and the specific palettes to use instead. Colors are selected everywhere by default in matplotlib and seaborn (the default matplotlib palette picks red/green/blue — highly saturated and nearly useless for a viewer whose eyes cannot tell red from green). The problem is real: the EU Data Visualisation Guide states that "1 in 12 European men suffer to some degree from red/green colour weakness" and that "palettes with red, orange, brown and green colours are inaccessible to a significant part of your audience." In statistical form, the R Journal paper quotes Ware (2012) that "about 10% of the male population" do not perform well on colorblind palettes, and David Nichols states "About 1 in 20 people are colorblind in some way. A person who is colorblind sees a reduced color space; two colors which appear distinct to a person with normal color vision may appear to be the same to a person who is colorblind." The resolution is not "try harder" — it is a concrete palette when categorical (Okabe-Ito), a concrete one when continuous/sequential (viridis, Mako, Rocket — the seaborn and matplotlib palettes are named in the paper), plus one failure-proof safety through: if you vary lightness, the chart still survives in black and white, so even a fully color-blind viewer can read it. The paper defines the four properties that every good palette must have: colorblind-safe, perceptual order (a monotonic change from light to dark), perceptual uniformity (a small step along the palette looks like the same step halfway through), and perceptual balance (no single color overshadows the rest). The rules that the iteration will use for the house-price branch: categorical `hue` → Okabe-Ito; heatmaps (`Vbar` correlation heatmap) → viridis or Mako; the defaults (even from seaborn) → never.

## Deep reads

### Source 1: EU Data Visualisation Guide — Accessible colour palettes
**URL:** https://data.europa.eu/apps/data-visualisation-guide/accessible-colour-palettes
- "Colour blindness and data visualisation... When one of these type of cones is not functioning properly, the ability to perceive a colour diminishes, leading to colour weakness. The most common colour weaknesses are protanomaly (red colour weakness) and green colour weakness (deuteranomaly). 1 in 12 European men suffer to some degree from red/green colour weakness, women are much less affected."
- "Because red and green colour weakness/blindness are the most common, combining and mixing red and green colours is not a good idea. Palettes with red, orange, brown and green colours are inaccessible to a significant part of your audience."
- Other problematic combinations: "pink-turquoise-grey and purple-blue."
- The lightness solution: "Colour combinations with varying lightness will still work when printed in black and white, and will be distinguishable by people suffering from any kind of colour weakness or colour blindness."
- "The colour blind safe categorical colour palettes are rare and hard to design" (ColorBrewer's colourblind-safe filter shows only one palette with a maximum of 4 colours).
- "A good tool to evaluate the colour blind safety of a colour palette for data visualisation is Viz Palette."
- Fallback: "Adding some spacing between neighbouring elements in a visualisation is a fallback strategy for when you don't have control over the used colours and you can't pick a colour blind safe palette."

### Source 2: Zeileis & Murrell — Coloring in R's Blind Spot (R Journal, 2023)
**URL:** https://journal.r-project.org/articles/RJ-2023-071/
- "Prior to version 4.0.0 R had a poor default color palette (using highly saturated red, green, blue, etc.) and provided very few alternative palettes, most of which also had poor perceptual properties (like the infamous rainbow palette)."
- Color is preattentive: "Color is a 'preattentive' visual feature, meaning that groups are identified rapidly and without conscious effort."
- "about 10% of the male population" do not perform well.
- The figure comparison of the old `"R3"` default: "highly saturated" colors, "for deuteranope viewers, the DAX and the SMI lines are difficult to distinguish from each other". The new `"R4"`: "an improvement". `"Okabe-Ito"`: "the palette was designed to be very robust under color vision deficiencies".
- The colors in `Okabe-Ito`: `#000000, #E69F00, #56B4E9, #009E73, #F0E442, #0072B2, #D55E00, #CC79A7, #999999`.
- The viridis palettes "come from the matplotlib Python library and work well for identifying features of interest in false-color images. This means that they should also work well for heatmaps."
- The seaborn palettes: `Mako` and `Rocket` "from the seaborn Python library with an emphasis on high chroma and a wide range of luminance. This makes these palettes a good choice for heatmaps."
- The four properties: "Colorblind-safe... Perceptual order... Perceptual uniformity... Perceptual balance... These properties are very difficult to achieve in a single palette."
- "The easiest approach to obtaining a colorblind-safe palette is by using a monotonic change in luminance."
- Robust defaults: Qualitative → `"Okabe-Ito"`, `"R4"`; Sequential → `"Blues 3"`, `"YlGnBu"`, `"Viridis"`; Diverging → `"Purple-Green"`, `"Blue-Red 3"`.

### Source 3: David Nichols — Colorblindness simulator
**URL:** https://davidmathlogic.com/colorblind/
- "About 1 in 20 people are colorblind in some way. Because of this, a person who is colorblind sees a reduced color space; two colors which appear distinct to a person with normal color vision may appear to be the same to a person who is colorblind."
- "Two colors which appear distinct to a person with normal color vision may appear to be the same to a person who is colorblind. This phenomenon is not random."
- "You should avoid the common practice of using red and green as contrasting colors."
- "Most people who are colorblind have some form of red-green colorblindness... To a person with one of these forms of colorblindness, it can difficult or impossible to distinguish whether a given color is red or green."
- Curated accessible palettes: IBM Design Library, Okabe & Ito 2002, Paul Tol sets of contrasting colours.

## The single fact

**Color is the one thing every visualization library assumes you know how to handle and nobody helps you with: the default palettes use red/green contrasts that 1 in 12 men cannot see, so the house-price branch switches to Okabe-Ito for `hue` (categorical), viridis/Mako for heatmaps, and always breaks the palette by lightness first — if it survives black and white, it survives every reader.**

## What is still missing

- A detailed style guide for the exact palette palette for the pandas/seaborn versions of these palettes.
- A discussion of the accessibility guidelines for screen readers (e.g. if the color is the only signal, a legend must also be present).
- The matplotlib `viridis` vs `seaborn` `rocket` differences in chronological order.

## Next targets

- Item 173: "Interactive Visualization — Plotly and When You Actually Need It" (interactivity for the correlations that no static chart shows)
- Item 174: "Production Patterns — Viz That Doesn't Break at 3am" (saving, sizing, reproducibility)
- Item 175: "Visualization as Communication (and Deception)" (Tufte, misdirection, the ethics of the story)
