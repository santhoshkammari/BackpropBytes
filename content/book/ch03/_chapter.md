# Chapter 3: Data Fundamentals

This chapter is about the work before the model: look at the data, clean it, build features, pick features, split it honestly, wrap preprocessing in pipelines, and keep data and labels healthy in production.
After it, you can explore a new dataset, prepare it without leakage, and set up checks that catch bad data early.

```mermaid
flowchart LR
    accTitle: Chapter 3: Data Fundamentals
    accDescr: Flowchart: 1. Data Exploration; 2. Data Cleaning and Feature Engineering; 3. Feature Selection and Data Splitting; 4. Preprocessing Pipelines; 5. Data Quality and Preparation; 6. ...
  S1["1. Data Exploration"] --> S2["2. Data Cleaning and<br/>Feature Engineering"]
  S2 --> S3["3. Feature Selection and<br/>Data Splitting"]
  S3 --> S4["4. Preprocessing Pipelines"]
  S4 --> S5["5. Data Quality and<br/>Preparation"]
  S5 --> S6["6. Nice to Know"]
  S1 -.- K1["Anscombe warning<br/>missing data types<br/>correlation traps"]
  S2 -.- K2["imputation, outliers<br/>scaling, encoding<br/>new features"]
  S3 -.- K3["filter, wrapper, embedded<br/>train, val, test<br/>stratified, time, group splits"]
  S4 -.- K4["Pipeline<br/>ColumnTransformer<br/>custom transformers"]
  S5 -.- K5["labels and agreement<br/>augmentation<br/>validation and drift"]
  S6 -.- K6["DVC, feature stores<br/>privacy laws<br/>data contracts"]
```

<figure class="dg">
<svg viewBox="0 0 480 476" role="img" aria-label="Sections 1 to 5 run top to bottom: explore, clean and build features, select and split, pipelines, quality in production. A bracket marks sections 2 to 4 as the leakage guard. A dashed arrow loops from production drift back to explore. Section 6 hangs below as tools around production."><title>Sections 1 to 5 run top to bottom: explore, clean and build features, select and split, pipelines, quality in production. A bracket marks sections 2 to 4 as the leakage guard. A dashed arrow loops from production drift back to explore. Section 6 hangs below as tools around production.</title><desc>The chapter is one path from first look to production, with leakage guarded in the middle and drift looping back to the start.</desc>
<defs><marker id="b0300a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0300b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">How the six sections connect</text>
<rect class="bxa" x="110" y="34" width="230" height="42" rx="6"/>
<text class="s" x="225" y="51" text-anchor="middle">1 Explore</text>
<text class="s m" x="225" y="68" text-anchor="middle">shape, missing, correlations</text>
<line class="la" x1="225" y1="76" x2="225" y2="108" marker-end="url(#b0300a)"/>
<text class="s ac" x="233" y="97">problems found</text>
<rect class="bxa" x="110" y="110" width="230" height="42" rx="6"/>
<text class="s" x="225" y="127" text-anchor="middle">2 Clean + build features</text>
<text class="s m" x="225" y="144" text-anchor="middle">impute, scale, encode, create</text>
<line class="la" x1="225" y1="152" x2="225" y2="184" marker-end="url(#b0300a)"/>
<text class="s ac" x="233" y="173">clean features</text>
<rect class="bxa" x="110" y="186" width="230" height="42" rx="6"/>
<text class="s" x="225" y="203" text-anchor="middle">3 Select + split</text>
<text class="s m" x="225" y="220" text-anchor="middle">filters, Lasso, honest splits</text>
<line class="la" x1="225" y1="228" x2="225" y2="260" marker-end="url(#b0300a)"/>
<text class="s ac" x="233" y="249">features + splits</text>
<rect class="bxa" x="110" y="262" width="230" height="42" rx="6"/>
<text class="s" x="225" y="279" text-anchor="middle">4 Pipelines</text>
<text class="s m" x="225" y="296" text-anchor="middle">fit on train, ship one file</text>
<line class="la" x1="225" y1="304" x2="225" y2="336" marker-end="url(#b0300a)"/>
<text class="s ac" x="233" y="325">deployed model</text>
<rect class="bxo" x="110" y="338" width="230" height="42" rx="6"/>
<text class="s" x="225" y="355" text-anchor="middle">5 Quality in production</text>
<text class="s m" x="225" y="372" text-anchor="middle">labels, validation, drift</text>
<path class="lw" d="M100,110 h-8 V304 h8"/>
<text class="s wa" x="82" y="207.0" text-anchor="middle" transform="rotate(-90 82 207.0)">guard against leakage</text>
<text class="s wa" x="64" y="207.0" text-anchor="middle" transform="rotate(-90 64 207.0)">fit on train only</text>
<path class="lw dash" d="M340,359 H372 V55 H342" marker-end="url(#b0300b)"/>
<text class="s wa" x="380" y="196">drift:</text>
<text class="s wa" x="380" y="214">explore</text>
<text class="s wa" x="380" y="232">again</text>
<line class="ln dash" x1="225" y1="380" x2="225" y2="420"/>
<rect class="bx" x="110" y="420" width="230" height="42" rx="6"/>
<text class="s" x="225" y="437" text-anchor="middle">6 Nice to know</text>
<text class="s m" x="225" y="454" text-anchor="middle">DVC, feature stores, privacy</text>
<text class="s m" x="233" y="405">tools around it</text>
</svg>
<figcaption>The chapter is one path from first look to production, with leakage guarded in the middle and drift looping back to the start.</figcaption>
</figure>
