# 175 — Visualization as Communication (and Deception)

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The leaf that names the double-edged property of every chart in this branch: the same technique that makes a chart read quickly is the one that makes it lie cleanly. The thesis is in the opening line of the textbook: "Data visualisation is the translation of data into visual form, and the usability of that translation determines whether the data informs, misleads, or is simply ignored." The standard for honest communication comes from Tufte: "There are two types of ink in a graphic — Data-ink (the measured quantities) and Non-data-ink (everything else)... Every pixel of ink should serve the data," and above all "Show the data." Communication is the happy path — Tufte called Minard's 1869 map of Napoleon's Russian campaign "probably the best statistical graphic ever drawn" because it plots six variables (army size, location, direction, and temperature) in one view — and deception is the mechanical path through the piece's "common causes of graphical distortions": "Non-Zero Baseline: Starting the y-axis at a value other than zero can exaggerate differences," "Inconsistent Scales: Using different scales for the x and y axes can distort perceived relationships," and "Slicing: Using too many slices in a pie chart." What makes deception a math problem, not a moral one, is the lie factor — "Lie Factor = (Size of effect in graphic) / (Size of effect in data), a value of 1.0 indicates an honest graphic. Values between 0.95 and 1.05 are acceptable" — with two worked case studies: The New York Times 1978 fuel-economy graphic got a lie factor of 14.8x ("visual change: 783% ... vs. data change: 53%"), and a broken y-axis got a lie factor of 36x ("visual change: 200% ... vs. data change: 5.6%"). The corruption stack is fully enumerated by the textbook: "Truncated Axes... a bar chart showing satisfaction scores of 4.1 vs. 4.3 on a scale starting at 4.0 makes a 5% difference look like a 300% difference"; "Misleading Area Encodings: doubling the radius of a circle quadruples its area"; "Colour Misuse: using a rainbow colour scale... is a common error"; "Over-Plotting: scatter plots with too many data points become opaque"; "Chart Type Mismatch: using a line chart for categorical data implies a continuous relationship." The GeeksforGeeks treatment of contextual integrity adds the implementation frame: "Ensure honest representation by starting axes at zero and keeping the lie factor close to 1," "Ensure numbers on graphics are proportional to the quantities measured." The good-communication examples anchor both ends — Minard's map (six variables, circular spanning) and John Snow's cholera map (spatial clustering around the Broad Street pump, an early example of geographic data visualization revealing causation). The publication checklist is the shield: "Is the data shown in meaningful comparison to something?", "Could I remove any element without losing information?" The house-price branch will take the warning to heart: the Ames heatmap uses a perceptually uniform viridis-scale qualitative set (not a rainbow), and the bar charts start on zero — because the moment you present to a reader you are either informing them or misleading them.

<figure class="dg">
<svg viewBox="0 0 440 312" role="img" aria-label="Two lie factor cases. New York Times 1978: the data grows 53 percent, from 18 to 27.5 miles per gallon, but the drawn lines grow 783 percent, from 0.6 to 5.3 inches, a lie factor of 14.8. Broken y-axis: the data grows 5.6 percent but the bars grow 200 percent, from 60 to 180 pixels, a lie factor of about 36."><title>Two lie factor cases. New York Times 1978: the data grows 53 percent, from 18 to 27.5 miles per gallon, but the drawn lines grow 783 percent, from 0.6 to 5.3 inches, a lie factor of 14.8. Broken y-axis: the data grows 5.6 percent but the bars grow 200 percent, from 60 to 180 pixels, a lie factor of about 36.</title><desc>An honest chart keeps the drawn change equal to the data change (lie factor 1); both graphics here inflate it many times over.</desc>
<text class="h" x="20" y="22">lie factor = drawn change ÷ data change</text>
<text class="s m" x="20" y="48">NYT 1978, fuel economy</text>
<text class="s" x="20" y="72">data</text>
<rect class="fm" x="80" y="60" width="90" height="12"/><text class="s" x="176" y="71">18 mpg</text>
<rect class="fm" x="80" y="76" width="138" height="12"/><text class="s" x="224" y="87">27.5 mpg</text>
<text class="s" x="420" y="80" text-anchor="end">+53%</text>
<text class="s wa" x="20" y="112">drawn</text>
<rect class="fw" x="80" y="100" width="22" height="12"/><text class="s" x="108" y="111">0.6 in</text>
<rect class="fw" x="80" y="116" width="191" height="12"/><text class="s" x="277" y="127">5.3 in</text>
<text class="s wa" x="420" y="120" text-anchor="end">+783%</text>
<rect class="bxw" x="80" y="138" width="340" height="26" rx="4"/><text class="s wa" x="250" y="156" text-anchor="middle">783 ÷ 53 = lie factor 14.8</text>
<path class="gr" d="M20,182 H420"/>
<text class="s m" x="20" y="204">broken y-axis</text>
<text class="s" x="20" y="228">data</text>
<rect class="fm" x="80" y="216" width="120" height="12"/><rect class="fm" x="80" y="232" width="127" height="12"/>
<text class="s" x="420" y="236" text-anchor="end">+5.6%</text>
<text class="s wa" x="20" y="268">drawn</text>
<rect class="fw" x="80" y="256" width="60" height="12"/><text class="s" x="146" y="267">60 px</text>
<rect class="fw" x="80" y="272" width="180" height="12"/><text class="s" x="266" y="283">180 px</text>
<text class="s wa" x="420" y="276" text-anchor="end">+200%</text>
<text class="s wa" x="420" y="304" text-anchor="end">200 ÷ 5.6 ≈ lie factor 36</text>
</svg>
<figcaption>An honest chart keeps the drawn change equal to the data change (lie factor 1); both graphics here inflate it many times over.</figcaption>
</figure>

## Deep reads

### Source 1: ChartBuddy — Tufte's six principles for graphical integrity
**URL:** https://chartbuddy.io/blog/tuftes-principles-for-graphical-integrity
- "Edward R. Tufte is a statistician and professor emeritus at Yale University, often called the 'Leonardo da Vinci of data.' His 1983 book *The Visual Display of Quantitative Information* revolutionized how designers, journalists, and analysts think about presenting data."
- "Tufte's core argument is simple but radical: graphical excellence is not about style — it's about truth."
- "Above all else, show the data." — Edward Tufte.
- Data-Ink Ratio: "Data-Ink Ratio = Data-Ink / Total Ink Used. A ratio of 1.0 means every drop of ink represents data. While this ideal is rarely achievable, Tufte argues designers should maximize this ratio by erasing non-data-ink (borders, backgrounds, unnecessary gridlines) and redundant data-ink (duplicate labels)."
- Lie Factor: "Lie Factor = (Size of effect in graphic) / (Size of effect in data). A Lie Factor of 1.0 indicates an honest graphic. Values between 0.95 and 1.05 are acceptable."
- Case 1 (fuel economy): "In 1978, The New York Times published a graphic showing fuel economy standards with severe perspective distortion, creating what Tufte called a 'whopping lie.' Lie Factor: 14.8x — Visual change: 783% (line lengths 0.6" to 5.3") vs. data change: 53% (18 to 27.5 mpg)."
- Case 2 (broken y-axis): "Breaking the y-axis is a common technique to exaggerate small differences. Lie Factor: 36x — Visual change: 200% (bar heights 60px to 180px) vs. data change: 5.6%."
- Minard's map: "Six variables are plotted: the size of the army, its location on a two-dimensional surface, direction of the army's movement, and temperature on various dates during the retreat from Moscow."
- Chartjunk: "Tufte coined the term 'The Duck' for graphics that sacrifice information clarity for artistic design — where the visual metaphor overwhelms the data." Common chartjunk to avoid: "3D effects, excessive gridlines, decorative backgrounds, redundant encoding."
- Checklist: "Is the data shown in meaningful comparison to something?", "Could I remove any element without losing information?"

<figure class="dg">
<svg viewBox="0 0 440 244" role="img" aria-label="Data-ink ratio equals data-ink divided by total ink. Left: the same three bars wrapped in a border, a shaded background, dense gridlines, 3D shadows and a legend, so most ink is not data. Right: only the bars, a baseline and direct labels, so almost all ink is data."><title>Data-ink ratio equals data-ink divided by total ink. Left: the same three bars wrapped in a border, a shaded background, dense gridlines, 3D shadows and a legend, so most ink is not data. Right: only the bars, a baseline and direct labels, so almost all ink is data.</title><desc>The data is the same three bars in both; the right one erases the ink that carries no data.</desc>
<text class="h" x="220" y="22" text-anchor="middle">data-ink ratio = data-ink ÷ total ink</text>
<rect class="bxw" x="14" y="40" width="196" height="150"/>
<rect class="fm" x="22" y="48" width="180" height="134" opacity="0.25"/>
<path class="gr" d="M30,64 H196 M30,80 H196 M30,96 H196 M30,112 H196 M30,128 H196 M30,144 H196 M30,160 H196"/>
<rect class="fm" x="48" y="104" width="26" height="70"/><rect class="fw" x="42" y="110" width="26" height="64"/>
<rect class="fm" x="92" y="80" width="26" height="94"/><rect class="fw" x="86" y="86" width="26" height="88"/>
<rect class="fm" x="136" y="120" width="26" height="54"/><rect class="fw" x="130" y="126" width="26" height="48"/>
<rect class="bx" x="164" y="52" width="34" height="22"/><text class="s" x="181" y="67" text-anchor="middle">key</text>
<path class="ln" d="M30,174 H196"/>
<rect class="fa" x="262" y="110" width="26" height="64"/><rect class="fa" x="306" y="86" width="26" height="88"/><rect class="fa" x="350" y="126" width="26" height="48"/>
<path class="ln" d="M250,174 H390"/>
<text class="s" x="275" y="190" text-anchor="middle">A</text><text class="s" x="319" y="190" text-anchor="middle">B</text><text class="s" x="363" y="190" text-anchor="middle">C</text>
<text class="s wa" x="112" y="214" text-anchor="middle">low ratio: border, shade,</text><text class="s wa" x="112" y="232" text-anchor="middle">grid, 3D, legend</text>
<text class="s ok" x="320" y="214" text-anchor="middle">high ratio: bars,</text><text class="s ok" x="320" y="232" text-anchor="middle">baseline, labels</text>
</svg>
<figcaption>The data is the same three bars in both; the right one erases the ink that carries no data.</figcaption>
</figure>

### Source 2: Textbook of Usability — Data Visualisation (Chapter 14)
**URL:** https://www.textbookofusability.com/chapter/data-visualisation.html
- "Data visualisation is the translation of data into visual form, and the usability of that translation determines whether the data informs, misleads, or is simply ignored."
- "His central concern is the data-to-ink ratio: the proportion of a graphic's ink (pixels, on screen) that represents actual data."
- "Tufte calls these non-data elements 'chartjunk.'"
- Lie factor: "Tufte defines the 'lie factor' as the ratio of the size of an effect shown in the graphic to the size of the effect in the data. A bar chart where doubling the data value quadruples the visual area (because the chart uses area rather than length) has a lie factor of 2. Truncated y-axes, perspective distortions, and area-based encodings are common sources of graphical dishonesty."
- Small multiples: "a series of similar charts, each showing a different slice of the data... exploit the viewer's ability to compare adjacent, identically formatted charts."
- Sparklines: "word-sized graphics embedded in text or tables that show the trend of a data series without axes, labels, or grid lines."
- "The Case Against Pie Charts: Pie charts use angle and area to encode values, encodings that rank poorly in Cleveland and McGill's hierarchy... With more than 5 segments, a bar chart is almost always preferable."
- Dashboards: "Fit on a single screen. Group related data. Provide context. Use appropriate chart types." Few's principles.
- "Common Visualisation Pitfalls: Truncated Axes... a 4.1 vs. 4.3 on a scale starting at 4.0 makes a 5% difference look like a 300% difference." "Misleading Area Encodings: doubling the radius of a circle quadruples its area." "Colour Misuse: Using a rainbow colour scale... is a common error." "Over-Plotting: Scatter plots with too many data points become opaque." "Chart Type Mismatch: using a line chart for categorical data implies a continuous relationship."
- Canonical examples: Minard's 1869 map (six variables), Snow's 1854 cholera map.

<figure class="dg">
<svg viewBox="0 0 440 268" role="img" aria-label="Truncated axis: scores 4.1 and 4.3. With the axis from 0 the two bars look almost equal. With the axis starting at 4.0 the bars show only 0.1 and 0.3, so the second bar is three times as tall, though the data differ by about 5 percent."><title>Truncated axis: scores 4.1 and 4.3. With the axis from 0 the two bars look almost equal. With the axis starting at 4.0 the bars show only 0.1 and 0.3, so the second bar is three times as tall, though the data differ by about 5 percent.</title><desc>Cutting the axis at 4.0 makes a 5% gap look like one bar three times the other.</desc>
<text class="h" x="115" y="22" text-anchor="middle">axis from 0</text><text class="h" x="325" y="22" text-anchor="middle">axis from 4.0</text>
<path class="ln" d="M50,40 V190 H200"/><text class="s m" x="44" y="194" text-anchor="end">0</text><text class="s m" x="44" y="46" text-anchor="end">5</text>
<rect class="fo" x="80" y="67" width="40" height="123"/><rect class="fo" x="140" y="61" width="40" height="129"/>
<text class="s" x="100" y="60" text-anchor="middle">4.1</text><text class="s" x="160" y="54" text-anchor="middle">4.3</text>
<path class="ln" d="M266,40 V190 H416"/><text class="s m" x="260" y="194" text-anchor="end">4.0</text><text class="s m" x="260" y="46" text-anchor="end">4.4</text>
<rect class="fw" x="296" y="152" width="40" height="38"/><rect class="fw" x="356" y="78" width="40" height="112"/>
<text class="s" x="316" y="145" text-anchor="middle">4.1</text><text class="s" x="376" y="71" text-anchor="middle">4.3</text>
<text class="s ok" x="125" y="216" text-anchor="middle">looks almost equal</text>
<text class="s wa" x="341" y="216" text-anchor="middle">looks 3× as big</text>
<text class="s m" x="220" y="254" text-anchor="middle">data: (4.3 − 4.1) ÷ 4.1 ≈ 5%</text>
</svg>
<figcaption>Cutting the axis at 4.0 makes a 5% gap look like one bar three times the other.</figcaption>
</figure>

### Source 3: GeeksforGeeks — Mastering Tufte's Data Visualization Principles
**URL:** https://www.geeksforgeeks.org/data-visualization/mastering-tuftes-data-visualization-principles/
- "Edward Tufte is a statistician and professor emeritus of political science, statistics and computer science at Yale University."
- Data-ink ratio: "Data-ink ratio = Data-ink / Total ink used to print the graphic."
- "Tufte splits ink used to display information into two categories: Data-ink and Non-data-ink."
- "Chartjunk is a term coined by Tufte to describe all the unnecessary or distracting elements in a data visualization that do not contribute to understanding the information being presented."
- "Non-Zero Baseline: Starting the y-axis at a value other than zero can exaggerate differences between data points." "Inconsistent Scales: Using different scales for the x and y axes can distort perceived relationships between variables." "Slicing: Using too many slices in a pie chart can make it hard to interpret, as small slices become difficult to distinguish."
- Contextual integrity: "the concept of creating visual displays that are consistent with the information they are meant to represent... Clarity and Accuracy, Informed Decisions, Accessibility."
- Challenge/solution table: "Ensure honest representation by starting axes at zero and keeping the lie factor close to 1," "Strip away non-essential elements and maximize the data-ink ratio," "Use small multiples or filter data."
- Best practices: "Proportional Representation: Ensure numbers on graphics are proportional to the quantities measured." "Avoid Extra Dimensions: Do not use extra dimensions unless necessary, especially in 3D visualizations." "Maintain Context: Ensure visuals provide a complete and balanced view of the data."

<figure class="dg">
<svg viewBox="0 0 440 258" role="img" aria-label="Showing a value that doubles. Bar length doubled is honest. A circle with its radius doubled has four times the area, which overstates the change. Scaling the area by two means multiplying the radius by the square root of 2, about 1.41."><title>Showing a value that doubles. Bar length doubled is honest. A circle with its radius doubled has four times the area, which overstates the change. Scaling the area by two means multiplying the radius by the square root of 2, about 1.41.</title><desc>Scale area, not radius: doubling a circle's radius draws four times the ink for twice the data.</desc>
<text class="h" x="20" y="22">the value doubles: 1 → 2</text>
<text class="s" x="20" y="56">length</text>
<rect class="fo" x="110" y="40" width="50" height="10"/><rect class="fo" x="110" y="56" width="100" height="10"/>
<text class="s ok" x="420" y="56" text-anchor="end">2× ink: honest</text>
<path class="gr" d="M20,82 H420"/>
<text class="s" x="20" y="134">radius 2×</text>
<circle class="fw" cx="128" cy="130" r="18"/><circle class="fw" cx="200" cy="130" r="36"/>
<text class="s wa" x="420" y="134" text-anchor="end">area 4×: lies</text>
<path class="gr" d="M20,178 H420"/>
<text class="s" x="20" y="222">radius ×√2</text>
<circle class="fo" cx="128" cy="218" r="18"/><circle class="fo" cx="190" cy="218" r="25.5"/>
<text class="s ok" x="420" y="222" text-anchor="end">area 2×: honest</text>
</svg>
<figcaption>Scale area, not radius: doubling a circle's radius draws four times the ink for twice the data.</figcaption>
</figure>

## The single fact

**A visualization is a communication channel that can convey truth or deception with the same mechanics — the lie factor equals the visual size of the effect divided by the size of the effect in the data, and its value should sit between 0.95 and 1.05 — so the honest chart maximizes the data-ink ratio, starts every axis at zero, labels everything, and passes a publish checklist that is just a lie-factor stress test: every element must carry data, every encoding must carry one, and the whole must survive the question "what would this look like if I changed nothing?"**

## What is still missing

- The full six-principle reading from Tufte's *Beautiful Evidence* (2006) — the sources treat the principles through secondary summaries, but not through Tufte's own text.
- A deep history of the deception side — Darrell Huff's *How to Lie with Statistics* (1954) is cited in the ChartBuddy references; a direct read of the definition would complete the deception canon.
- The modern dashboard ethics literature (Cairo 2016 *The Truthful Art*) is referenced in the textbook but was not directly read in this session.
- The code-level consequence of the lie factor for plotly — the interactive chart's default is to exaggerate nothing, but hover text is a mild deception if it shows interpolated values without denoting them.

## Next targets

- Item 176: "Testing: usign matplotlib and numpy plot the ftpo loss." — the last leaf in the plotting branch, plotting the FTPO loss function.
- Item 177+: the next chapter of the tree, whatever follows the visualization branch at index 177.
