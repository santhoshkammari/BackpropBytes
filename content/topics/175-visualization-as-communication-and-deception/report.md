# 175 — Visualization as Communication (and Deception)

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The leaf that names the double-edged property of every chart in this branch: the same technique that makes a chart read quickly is the one that makes it lie cleanly. The thesis is in the opening line of the textbook: "Data visualisation is the translation of data into visual form, and the usability of that translation determines whether the data informs, misleads, or is simply ignored." The standard for honest communication comes from Tufte: "There are two types of ink in a graphic — Data-ink (the measured quantities) and Non-data-ink (everything else)... Every pixel of ink should serve the data," and above all "Show the data." Communication is the happy path — Tufte called Minard's 1869 map of Napoleon's Russian campaign "probably the best statistical graphic ever drawn" because it plots six variables (army size, location, direction, and temperature) in one view — and deception is the mechanical path through the piece's "common causes of graphical distortions": "Non-Zero Baseline: Starting the y-axis at a value other than zero can exaggerate differences," "Inconsistent Scales: Using different scales for the x and y axes can distort perceived relationships," and "Slicing: Using too many slices in a pie chart." What makes deception a math problem, not a moral one, is the lie factor — "Lie Factor = (Size of effect in graphic) / (Size of effect in data), a value of 1.0 indicates an honest graphic. Values between 0.95 and 1.05 are acceptable" — with two worked case studies: The New York Times 1978 fuel-economy graphic got a lie factor of 14.8x ("visual change: 783% ... vs. data change: 53%"), and a broken y-axis got a lie factor of 36x ("visual change: 200% ... vs. data change: 5.6%"). The corruption stack is fully enumerated by the textbook: "Truncated Axes... a bar chart showing satisfaction scores of 4.1 vs. 4.3 on a scale starting at 4.0 makes a 5% difference look like a 300% difference"; "Misleading Area Encodings: doubling the radius of a circle quadruples its area"; "Colour Misuse: using a rainbow colour scale... is a common error"; "Over-Plotting: scatter plots with too many data points become opaque"; "Chart Type Mismatch: using a line chart for categorical data implies a continuous relationship." The GeeksforGeeks treatment of contextual integrity adds the implementation frame: "Ensure honest representation by starting axes at zero and keeping the lie factor close to 1," "Ensure numbers on graphics are proportional to the quantities measured." The good-communication examples anchor both ends — Minard's map (six variables, circular spanning) and John Snow's cholera map (spatial clustering around the Broad Street pump, an early example of geographic data visualization revealing causation). The publication checklist is the shield: "Is the data shown in meaningful comparison to something?", "Could I remove any element without losing information?" The house-price branch will take the warning to heart: the Ames heatmap uses a perceptually uniform viridis-scale qualitative set (not a rainbow), and the bar charts start on zero — because the moment you present to a reader you are either informing them or misleading them.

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
