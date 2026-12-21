# 172 — The Color Problem Nobody Talks About

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The reason your default colors are bad, and the specific palettes to use instead. Colors are selected everywhere by default in matplotlib and seaborn (the default matplotlib palette picks red/green/blue — highly saturated and nearly useless for a viewer whose eyes cannot tell red from green). The problem is real: the EU Data Visualisation Guide states that "1 in 12 European men suffer to some degree from red/green colour weakness" and that "palettes with red, orange, brown and green colours are inaccessible to a significant part of your audience." In statistical form, the R Journal paper quotes Ware (2012) that "about 10% of the male population" do not perform well on colorblind palettes, and David Nichols states "About 1 in 20 people are colorblind in some way. A person who is colorblind sees a reduced color space; two colors which appear distinct to a person with normal color vision may appear to be the same to a person who is colorblind." The resolution is not "try harder" — it is a concrete palette when categorical (Okabe-Ito), a concrete one when continuous/sequential (viridis, Mako, Rocket — the seaborn and matplotlib palettes are named in the paper), plus one failure-proof safety through: if you vary lightness, the chart still survives in black and white, so even a fully color-blind viewer can read it. The paper defines the four properties that every good palette must have: colorblind-safe, perceptual order (a monotonic change from light to dark), perceptual uniformity (a small step along the palette looks like the same step halfway through), and perceptual balance (no single color overshadows the rest). The rules that the iteration will use for the house-price branch: categorical `hue` → Okabe-Ito; heatmaps (`Vbar` correlation heatmap) → viridis or Mako; the defaults (even from seaborn) → never.

<figure class="dg">
<svg viewBox="0 0 440 196" role="img" aria-label="How common color weakness is: 1 in 12 European men have some red-green color weakness, about 10 percent of men in Ware 2012, and about 1 in 20 people are colorblind in some way. Each row of dots marks one affected person among 12, 10 and 20."><title>How common color weakness is: 1 in 12 European men have some red-green color weakness, about 10 percent of men in Ware 2012, and about 1 in 20 people are colorblind in some way. Each row of dots marks one affected person among 12, 10 and 20.</title><desc>In any room of readers, about one in a dozen men may see your two "different" colors as the same.</desc>
<text class="s" x="20" y="24">1 in 12 European men</text><text class="s m" x="420" y="24" text-anchor="end">EU guide</text>
<circle class="fw" cx="30" cy="42" r="7"/>
<circle class="fm" cx="62" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="94" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="126" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="158" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="190" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="222" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="254" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="286" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="318" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="350" cy="42" r="7" opacity="0.5"/>
<circle class="fm" cx="382" cy="42" r="7" opacity="0.5"/>
<text class="s" x="20" y="80">about 10% of men</text><text class="s m" x="420" y="80" text-anchor="end">Ware 2012</text>
<circle class="fw" cx="30" cy="98" r="7"/>
<circle class="fm" cx="62" cy="98" r="7" opacity="0.5"/>
<circle class="fm" cx="94" cy="98" r="7" opacity="0.5"/>
<circle class="fm" cx="126" cy="98" r="7" opacity="0.5"/>
<circle class="fm" cx="158" cy="98" r="7" opacity="0.5"/>
<circle class="fm" cx="190" cy="98" r="7" opacity="0.5"/>
<circle class="fm" cx="222" cy="98" r="7" opacity="0.5"/>
<circle class="fm" cx="254" cy="98" r="7" opacity="0.5"/>
<circle class="fm" cx="286" cy="98" r="7" opacity="0.5"/>
<circle class="fm" cx="318" cy="98" r="7" opacity="0.5"/>
<text class="s" x="20" y="136">1 in 20 people</text><text class="s m" x="420" y="136" text-anchor="end">Nichols</text>
<circle class="fw" cx="30.0" cy="154" r="7"/>
<circle class="fm" cx="49.6" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="69.2" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="88.80000000000001" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="108.4" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="128.0" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="147.60000000000002" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="167.20000000000002" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="186.8" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="206.4" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="226.0" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="245.60000000000002" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="265.20000000000005" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="284.8" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="304.40000000000003" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="324.0" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="343.6" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="363.20000000000005" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="382.8" cy="154" r="7" opacity="0.5"/>
<circle class="fm" cx="402.40000000000003" cy="154" r="7" opacity="0.5"/>
<text class="s m" x="220" y="188" text-anchor="middle">highlighted: a reader who may not tell your colors apart</text>
</svg>
<figcaption>In any room of readers, about one in a dozen men may see your two "different" colors as the same.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 236" role="img" aria-label="Hue versus lightness. Top: three colors that differ mainly in hue can turn into almost the same gray in black and white or for a colorblind reader. Bottom: one hue in four lightness steps stays four distinct grays."><title>Hue versus lightness. Top: three colors that differ mainly in hue can turn into almost the same gray in black and white or for a colorblind reader. Bottom: one hue in four lightness steps stays four distinct grays.</title><desc>Hue alone can vanish in print or for a colorblind reader; steps in lightness survive both.</desc>
<defs><marker id="d171a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="18">your palette</text><text class="s m" x="270" y="18">in black and white</text>
<text class="s wa" x="20" y="42">change hue only</text>
<rect class="fa" x="20" y="52" width="34" height="34"/><rect class="fo" x="60" y="52" width="34" height="34"/><rect class="fw" x="100" y="52" width="34" height="34"/>
<path class="ln" d="M160,69 H250" marker-end="url(#d171a)"/>
<rect class="fm" x="270" y="52" width="34" height="34" opacity="0.6"/><rect class="fm" x="310" y="52" width="34" height="34" opacity="0.6"/><rect class="fm" x="350" y="52" width="34" height="34" opacity="0.6"/>
<text class="s wa" x="270" y="106">can look the same</text>
<path class="gr" d="M20,122 H420"/>
<text class="s ok" x="20" y="146">change lightness</text>
<rect class="fa" x="20" y="156" width="34" height="34" opacity="0.25"/><rect class="fa" x="60" y="156" width="34" height="34" opacity="0.5"/><rect class="fa" x="100" y="156" width="34" height="34" opacity="0.75"/><rect class="fa" x="140" y="156" width="34" height="34"/>
<path class="ln" d="M190,173 H250" marker-end="url(#d171a)"/>
<rect class="fm" x="270" y="156" width="34" height="34" opacity="0.25"/><rect class="fm" x="310" y="156" width="34" height="34" opacity="0.5"/><rect class="fm" x="350" y="156" width="34" height="34" opacity="0.75"/><rect class="fm" x="390" y="156" width="34" height="34"/>
<text class="s ok" x="270" y="210">still four steps</text>
</svg>
<figcaption>Hue alone can vanish in print or for a colorblind reader; steps in lightness survive both.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 450 262" role="img" aria-label="Three palette types and their robust defaults. Qualitative for categories: distinct colors with no order, Okabe-Ito or R4, used for hue in the Ames plots. Sequential for low to high: one ramp in lightness, Viridis, YlGnBu or Blues 3, used for the Ames heatmap. Diverging for values above and below a middle: two ramps meeting at a neutral middle, Purple-Green or Blue-Red 3."><title>Three palette types and their robust defaults. Qualitative for categories: distinct colors with no order, Okabe-Ito or R4, used for hue in the Ames plots. Sequential for low to high: one ramp in lightness, Viridis, YlGnBu or Blues 3, used for the Ames heatmap. Diverging for values above and below a middle: two ramps meeting at a neutral middle, Purple-Green or Blue-Red 3.</title><desc>Match the palette to the data: no order for categories, one lightness ramp for amounts, two ramps for above and below a middle.</desc>
<text class="h" x="20" y="34">qualitative</text><text class="s m" x="20" y="52">categories</text>
<rect class="fa" x="150" y="24" width="24" height="24"/><rect class="fo" x="176" y="24" width="24" height="24"/><rect class="fw" x="202" y="24" width="24" height="24"/><rect class="fm" x="228" y="24" width="24" height="24"/><rect class="fa" x="254" y="24" width="24" height="24" opacity="0.4"/>
<text class="s" x="300" y="34">Okabe-Ito, R4</text><text class="s ok" x="300" y="52">Ames: hue</text>
<path class="gr" d="M20,70 H430"/>
<text class="h" x="20" y="104">sequential</text><text class="s m" x="20" y="122">low → high</text>
<rect class="fa" x="150" y="94" width="24" height="24" opacity="0.15"/><rect class="fa" x="176" y="94" width="24" height="24" opacity="0.3"/><rect class="fa" x="202" y="94" width="24" height="24" opacity="0.5"/><rect class="fa" x="228" y="94" width="24" height="24" opacity="0.7"/><rect class="fa" x="254" y="94" width="24" height="24"/>
<text class="s" x="300" y="104">Viridis, YlGnBu,</text><text class="s" x="300" y="122">Blues 3</text><text class="s ok" x="300" y="140">Ames: heatmap</text>
<path class="gr" d="M20,156 H430"/>
<text class="h" x="20" y="190">diverging</text><text class="s m" x="20" y="208">below / above</text><text class="s m" x="20" y="226">a middle</text>
<rect class="fa" x="150" y="180" width="24" height="24"/><rect class="fa" x="176" y="180" width="24" height="24" opacity="0.5"/><rect class="bx" x="202" y="180" width="24" height="24"/><rect class="fo" x="228" y="180" width="24" height="24" opacity="0.5"/><rect class="fo" x="254" y="180" width="24" height="24"/>
<text class="s" x="300" y="190">Purple-Green,</text><text class="s" x="300" y="208">Blue-Red 3</text>
<text class="s m" x="214" y="226" text-anchor="middle">neutral middle</text>
</svg>
<figcaption>Match the palette to the data: no order for categories, one lightness ramp for amounts, two ramps for above and below a middle.</figcaption>
</figure>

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
