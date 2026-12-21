# Gaussian Processes & Bayesian Optimization

## Idea
A Gaussian Process is a distribution over functions: it predicts a value and an error bar everywhere, and the kernel is the main modeling choice. Bayesian Optimization uses such a surrogate to choose the next expensive evaluation wisely.

## Picture
```mermaid
flowchart LR
    accTitle: Gaussian Processes & Bayesian Optimization
    accDescr: Flowchart: Few data points 3 weather stations; Choose kernel Matérn-5/2, RBF, periodic; GP posterior mean and variance everywhere; Scale problem O(n³) sparse GPs, inducing points; ...
  D["Few data points<br/>3 weather stations"] --> K["Choose kernel<br/>Matérn-5/2, RBF, periodic"]
  K --> GP["GP posterior<br/>mean and variance everywhere"]
  GP --> S["Scale problem O(n³)<br/>sparse GPs, inducing points"]
  GP --> A["Acquisition function<br/>EI, UCB, PI"]
  A --> E["Evaluate expensive<br/>function at best point"]
  E -->|"add result, refit"| GP
  E --> MF["Multi-fidelity<br/>Hyperband, BOHB"]
```

Gaussian Processes give regression and classification with built-in uncertainty estimates — exact tool when data is scarce and every prediction needs error bars. Origin in geostatistics in 1960s under name **kriging**, after South African mining engineer Danie Krige. Carl Rasmussen and Christopher Williams’ 2006 textbook formalized them for machine learning. GPs also power Bayesian Optimization — most sample-efficient method we have for tuning expensive black-box functions.

## The Weather Station Problem

Imagine meteorologist job. Three weather stations scattered across valley. Station A near lake reads 18°C. Station B on ridge reads 12°C. Station C in town center reads 20°C. Farmer calls: “What’s temperature at my field, 3 km east of Station A?”

Could fit straight line. Or parabola. Or wiggly polynomial through all three points. Each choice commits to specific shape, too early with only three data points. Better answer: “Given three readings and assumption that temperature changes smoothly over short distances, field is probably around 17°C — but confidence is low. Want more confidence? Give more stations.” That’s what Gaussian Process does. No single curve. It considers *all* smooth curves passing near data and scores which look more plausible. Where data is dense, plausible curves agree and uncertainty stays low. Where data is sparse, curves fan out and uncertainty rises.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Temperature along the valley from 0 to 10 km. Three stations: 18 degrees at 2 km, 12 at 5 km, 20 at 8 km. Many plausible curves pass near the stations; the shaded band is thin at the stations and wide far from them."><title>Temperature along the valley from 0 to 10 km. Three stations: 18 degrees at 2 km, 12 at 5 km, 20 at 8 km. Many plausible curves pass near the stations; the shaded band is thin at the stations and wide far from them.</title><desc>All the plausible curves pinch together at the three stations and fan out between and beyond them.</desc>
<path class="fa" opacity="0.15" d="M50.0,56.2 L54.1,57.2 L58.2,58.3 L62.3,59.5 L66.4,60.9 L70.5,62.4 L74.6,64.0 L78.7,65.7 L82.8,67.6 L86.9,69.6 L91.0,71.8 L95.1,74.0 L99.2,76.4 L103.3,79.0 L107.4,81.6 L111.5,84.4 L115.6,87.1 L119.7,89.9 L123.8,92.6 L127.9,95.0 L132.0,97.0 L136.1,98.5 L140.2,99.6 L144.3,100.4 L148.4,101.3 L152.5,102.2 L156.6,103.2 L160.7,104.4 L164.8,105.7 L168.9,107.2 L173.0,108.9 L177.1,110.7 L181.2,112.7 L185.3,114.8 L189.4,117.0 L193.5,119.3 L197.6,121.8 L201.7,124.3 L205.8,126.8 L209.9,129.4 L214.0,131.9 L218.1,134.5 L222.2,137.0 L226.3,139.4 L230.4,141.7 L234.5,143.8 L238.6,145.7 L242.7,147.3 L246.8,148.5 L250.9,149.1 L255.0,149.1 L259.1,148.3 L263.2,146.9 L267.3,144.9 L271.4,142.5 L275.5,139.8 L279.6,137.0 L283.7,133.9 L287.8,130.7 L291.9,127.5 L296.0,124.2 L300.1,120.9 L304.2,117.6 L308.3,114.4 L312.4,111.2 L316.5,108.1 L320.6,105.1 L324.7,102.3 L328.8,99.5 L332.9,97.0 L337.0,94.6 L341.1,92.4 L345.2,90.5 L349.3,88.7 L353.4,87.1 L357.5,85.7 L361.6,84.4 L365.7,83.3 L369.8,82.2 L373.9,80.9 L378.0,79.3 L382.1,77.1 L386.2,74.6 L390.3,71.9 L394.4,69.1 L398.5,66.4 L402.6,63.8 L406.7,61.2 L410.8,58.9 L414.9,56.6 L419.0,54.6 L423.1,52.7 L427.2,50.9 L431.3,49.3 L435.4,47.9 L439.5,46.6 L443.6,45.5 L447.7,44.4 L451.8,43.6 L455.9,42.8 L460.0,42.2 L460.0,114.0 L455.9,112.2 L451.8,110.3 L447.7,108.4 L443.6,106.6 L439.5,104.7 L435.4,102.9 L431.3,101.1 L427.2,99.4 L423.1,97.7 L419.0,96.1 L414.9,94.6 L410.8,93.2 L406.7,91.9 L402.6,90.8 L398.5,89.8 L394.4,89.1 L390.3,88.7 L386.2,88.7 L382.1,89.3 L378.0,90.5 L373.9,92.6 L369.8,95.4 L365.7,98.7 L361.6,102.2 L357.5,106.0 L353.4,109.8 L349.3,113.6 L345.2,117.5 L341.1,121.3 L337.0,125.0 L332.9,128.6 L328.8,132.2 L324.7,135.6 L320.6,138.8 L316.5,141.8 L312.4,144.7 L308.3,147.3 L304.2,149.7 L300.1,151.9 L296.0,153.8 L291.9,155.4 L287.8,156.8 L283.7,157.9 L279.6,158.7 L275.5,159.3 L271.4,159.7 L267.3,159.9 L263.2,160.0 L259.1,160.1 L255.0,160.4 L250.9,160.9 L246.8,161.5 L242.7,162.2 L238.6,162.8 L234.5,163.3 L230.4,163.4 L226.3,163.4 L222.2,163.0 L218.1,162.4 L214.0,161.5 L209.9,160.4 L205.8,158.9 L201.7,157.2 L197.6,155.3 L193.5,153.1 L189.4,150.7 L185.3,148.1 L181.2,145.3 L177.1,142.4 L173.0,139.3 L168.9,136.0 L164.8,132.7 L160.7,129.3 L156.6,125.9 L152.5,122.5 L148.4,119.1 L144.3,115.8 L140.2,112.8 L136.1,110.3 L132.0,108.3 L127.9,107.1 L123.8,106.7 L119.7,106.7 L115.6,107.1 L111.5,107.8 L107.4,108.7 L103.3,109.7 L99.2,110.8 L95.1,112.0 L91.0,113.3 L86.9,114.7 L82.8,116.1 L78.7,117.5 L74.6,119.0 L70.5,120.5 L66.4,122.0 L62.3,123.5 L58.2,125.0 L54.1,126.5 L50.0,128.0 Z"/>
<path class="ln" d="M50.0,103.8 L54.1,103.3 L58.2,102.6 L62.3,101.7 L66.4,100.8 L70.5,100.0 L74.6,99.3 L78.7,98.7 L82.8,98.3 L86.9,98.1 L91.0,98.0 L95.1,97.9 L99.2,97.9 L103.3,97.8 L107.4,98.0 L111.5,98.2 L115.6,98.6 L119.7,99.1 L123.8,99.8 L127.9,100.7 L132.0,102.0 L136.1,103.5 L140.2,105.3 L144.3,107.3 L148.4,109.4 L152.5,111.6 L156.6,114.0 L160.7,116.7 L164.8,119.4 L168.9,122.3 L173.0,125.3 L177.1,128.4 L181.2,131.7 L185.3,134.9 L189.4,138.0 L193.5,140.8 L197.6,143.4 L201.7,145.7 L205.8,147.9 L209.9,149.9 L214.0,151.7 L218.1,153.1 L222.2,154.3 L226.3,155.3 L230.4,156.2 L234.5,156.8 L238.6,157.4 L242.7,157.7 L246.8,157.6 L250.9,157.2 L255.0,156.6 L259.1,155.6 L263.2,154.4 L267.3,153.0 L271.4,151.5 L275.5,149.7 L279.6,147.8 L283.7,145.7 L287.8,143.4 L291.9,140.9 L296.0,138.3 L300.1,135.4 L304.2,132.3 L308.3,128.9 L312.4,125.5 L316.5,122.0 L320.6,118.6 L324.7,115.1 L328.8,111.8 L332.9,108.7 L337.0,105.6 L341.1,102.6 L345.2,99.9 L349.3,97.2 L353.4,94.7 L357.5,92.2 L361.6,90.0 L365.7,87.9 L369.8,86.2 L373.9,85.0 L378.0,84.2 L382.1,83.9 L386.2,83.9 L390.3,84.0 L394.4,84.2 L398.5,84.4 L402.6,84.8 L406.7,85.1 L410.8,85.7 L414.9,86.5 L419.0,87.6 L423.1,89.1 L427.2,90.8 L431.3,92.7 L435.4,94.7 L439.5,96.8 L443.6,98.8 L447.7,100.7 L451.8,102.5 L455.9,104.0 L460.0,105.5"/>
<path class="ln" d="M50.0,94.3 L54.1,93.1 L58.2,92.0 L62.3,90.9 L66.4,89.8 L70.5,88.9 L74.6,88.1 L78.7,87.6 L82.8,87.3 L86.9,87.2 L91.0,87.4 L95.1,87.7 L99.2,88.2 L103.3,89.0 L107.4,90.0 L111.5,91.1 L115.6,92.5 L119.7,94.1 L123.8,96.1 L127.9,98.1 L132.0,100.4 L136.1,102.7 L140.2,105.1 L144.3,107.2 L148.4,109.1 L152.5,110.9 L156.6,112.5 L160.7,114.0 L164.8,115.3 L168.9,116.5 L173.0,117.7 L177.1,118.9 L181.2,120.1 L185.3,121.3 L189.4,122.6 L193.5,124.2 L197.6,126.2 L201.7,128.5 L205.8,131.0 L209.9,133.6 L214.0,136.2 L218.1,138.7 L222.2,141.1 L226.3,143.3 L230.4,145.4 L234.5,147.3 L238.6,149.1 L242.7,150.7 L246.8,152.1 L250.9,153.1 L255.0,153.8 L259.1,154.1 L263.2,154.1 L267.3,153.8 L271.4,153.2 L275.5,152.3 L279.6,151.1 L283.7,149.5 L287.8,147.8 L291.9,145.8 L296.0,143.7 L300.1,141.3 L304.2,138.8 L308.3,135.9 L312.4,132.8 L316.5,129.7 L320.6,126.6 L324.7,123.4 L328.8,120.1 L332.9,116.8 L337.0,113.6 L341.1,110.4 L345.2,107.1 L349.3,103.8 L353.4,100.4 L357.5,97.0 L361.6,93.5 L365.7,90.2 L369.8,87.0 L373.9,84.0 L378.0,81.2 L382.1,78.5 L386.2,75.9 L390.3,73.8 L394.4,71.9 L398.5,70.2 L402.6,68.7 L406.7,67.4 L410.8,66.2 L414.9,65.4 L419.0,64.8 L423.1,64.4 L427.2,64.3 L431.3,64.5 L435.4,65.0 L439.5,65.6 L443.6,66.3 L447.7,67.0 L451.8,67.7 L455.9,68.4 L460.0,69.2"/>
<path class="ln" d="M50.0,63.2 L54.1,65.2 L58.2,67.2 L62.3,69.3 L66.4,71.4 L70.5,73.6 L74.6,75.8 L78.7,78.2 L82.8,80.6 L86.9,83.0 L91.0,85.3 L95.1,87.4 L99.2,89.4 L103.3,91.2 L107.4,92.9 L111.5,94.4 L115.6,95.8 L119.7,97.1 L123.8,98.3 L127.9,99.2 L132.0,100.0 L136.1,100.6 L140.2,101.3 L144.3,102.1 L148.4,103.2 L152.5,104.5 L156.6,105.9 L160.7,107.6 L164.8,109.5 L168.9,111.6 L173.0,114.0 L177.1,116.5 L181.2,119.1 L185.3,121.8 L189.4,124.4 L193.5,127.0 L197.6,129.7 L201.7,132.4 L205.8,135.2 L209.9,137.9 L214.0,140.4 L218.1,142.7 L222.2,144.8 L226.3,146.7 L230.4,148.2 L234.5,149.5 L238.6,150.6 L242.7,151.4 L246.8,151.9 L250.9,152.0 L255.0,151.6 L259.1,150.8 L263.2,149.5 L267.3,147.9 L271.4,145.9 L275.5,143.6 L279.6,140.9 L283.7,137.9 L287.8,134.7 L291.9,131.3 L296.0,127.8 L300.1,124.2 L304.2,120.7 L308.3,117.3 L312.4,113.9 L316.5,110.5 L320.6,107.1 L324.7,103.8 L328.8,100.9 L332.9,98.2 L337.0,95.8 L341.1,93.6 L345.2,91.8 L349.3,90.1 L353.4,88.5 L357.5,87.1 L361.6,85.9 L365.7,84.8 L369.8,83.9 L373.9,83.2 L378.0,82.4 L382.1,81.7 L386.2,81.0 L390.3,80.3 L394.4,79.7 L398.5,79.1 L402.6,78.8 L406.7,78.6 L410.8,78.5 L414.9,78.5 L419.0,78.4 L423.1,78.0 L427.2,77.4 L431.3,76.5 L435.4,75.5 L439.5,74.5 L443.6,73.5 L447.7,72.6 L451.8,71.8 L455.9,71.1 L460.0,70.6"/>
<path class="ln" d="M50.0,75.6 L54.1,75.0 L58.2,74.5 L62.3,74.3 L66.4,74.3 L70.5,74.6 L74.6,75.1 L78.7,75.9 L82.8,77.0 L86.9,78.4 L91.0,80.0 L95.1,81.8 L99.2,83.9 L103.3,86.2 L107.4,88.7 L111.5,91.3 L115.6,94.1 L119.7,96.9 L123.8,99.7 L127.9,102.5 L132.0,105.2 L136.1,108.0 L140.2,110.6 L144.3,113.3 L148.4,115.9 L152.5,118.5 L156.6,121.1 L160.7,123.6 L164.8,126.1 L168.9,128.4 L173.0,130.8 L177.1,133.1 L181.2,135.4 L185.3,137.7 L189.4,140.0 L193.5,142.2 L197.6,144.2 L201.7,146.2 L205.8,148.1 L209.9,149.7 L214.0,151.1 L218.1,152.2 L222.2,153.0 L226.3,153.5 L230.4,153.8 L234.5,153.9 L238.6,153.5 L242.7,153.0 L246.8,152.2 L250.9,151.3 L255.0,150.2 L259.1,148.8 L263.2,147.2 L267.3,145.5 L271.4,143.7 L275.5,141.8 L279.6,139.9 L283.7,137.9 L287.8,135.8 L291.9,133.5 L296.0,131.3 L300.1,129.1 L304.2,127.0 L308.3,124.7 L312.4,122.4 L316.5,120.0 L320.6,117.4 L324.7,115.0 L328.8,112.7 L332.9,110.4 L337.0,108.3 L341.1,106.1 L345.2,104.0 L349.3,102.0 L353.4,100.0 L357.5,98.1 L361.6,96.4 L365.7,94.8 L369.8,93.4 L373.9,92.2 L378.0,91.1 L382.1,90.2 L386.2,89.5 L390.3,89.0 L394.4,88.8 L398.5,89.1 L402.6,90.0 L406.7,91.2 L410.8,92.8 L414.9,94.5 L419.0,96.5 L423.1,98.6 L427.2,100.8 L431.3,103.1 L435.4,105.4 L439.5,107.7 L443.6,110.0 L447.7,112.4 L451.8,115.1 L455.9,117.8 L460.0,120.4"/>
<path class="la" d="M50.0,92.1 L54.1,91.9 L58.2,91.7 L62.3,91.5 L66.4,91.5 L70.5,91.5 L74.6,91.5 L78.7,91.6 L82.8,91.8 L86.9,92.1 L91.0,92.5 L95.1,93.0 L99.2,93.6 L103.3,94.3 L107.4,95.1 L111.5,96.1 L115.6,97.1 L119.7,98.3 L123.8,99.6 L127.9,101.1 L132.0,102.7 L136.1,104.4 L140.2,106.2 L144.3,108.1 L148.4,110.2 L152.5,112.3 L156.6,114.6 L160.7,116.9 L164.8,119.2 L168.9,121.6 L173.0,124.1 L177.1,126.5 L181.2,129.0 L185.3,131.4 L189.4,133.9 L193.5,136.2 L197.6,138.5 L201.7,140.7 L205.8,142.9 L209.9,144.9 L214.0,146.7 L218.1,148.5 L222.2,150.0 L226.3,151.4 L230.4,152.6 L234.5,153.5 L238.6,154.3 L242.7,154.7 L246.8,155.0 L250.9,155.0 L255.0,154.7 L259.1,154.2 L263.2,153.4 L267.3,152.4 L271.4,151.1 L275.5,149.6 L279.6,147.8 L283.7,145.9 L287.8,143.8 L291.9,141.5 L296.0,139.0 L300.1,136.4 L304.2,133.7 L308.3,130.8 L312.4,127.9 L316.5,125.0 L320.6,121.9 L324.7,118.9 L328.8,115.9 L332.9,112.8 L337.0,109.8 L341.1,106.9 L345.2,104.0 L349.3,101.1 L353.4,98.4 L357.5,95.8 L361.6,93.3 L365.7,91.0 L369.8,88.8 L373.9,86.8 L378.0,84.9 L382.1,83.2 L386.2,81.7 L390.3,80.3 L394.4,79.1 L398.5,78.1 L402.6,77.3 L406.7,76.6 L410.8,76.0 L414.9,75.6 L419.0,75.3 L423.1,75.2 L427.2,75.2 L431.3,75.2 L435.4,75.4 L439.5,75.7 L443.6,76.0 L447.7,76.4 L451.8,76.9 L455.9,77.5 L460.0,78.1"/>
<path class="lo dash" d="M132.0,108.0 V226"/>
<circle class="fo" cx="132" cy="102" r="5"/>
<text class="s ok" x="132" y="234" text-anchor="middle">A 18°C</text>
<path class="lo dash" d="M255.0,162.0 V226"/>
<circle class="fo" cx="255" cy="156" r="5"/>
<text class="s ok" x="255" y="234" text-anchor="middle">B 12°C</text>
<path class="lo dash" d="M378.0,90.0 V226"/>
<circle class="fo" cx="378" cy="84" r="5"/>
<text class="s ok" x="378" y="234" text-anchor="middle">C 20°C</text>
<path class="ln" d="M50,30 V240 H464"/>
<path class="ln" d="M50.0,240 v5"/>
<text class="s m" x="50" y="260" text-anchor="middle">0</text>
<path class="ln" d="M132.0,240 v5"/>
<text class="s m" x="132" y="260" text-anchor="middle">2</text>
<path class="ln" d="M214.0,240 v5"/>
<text class="s m" x="214" y="260" text-anchor="middle">4</text>
<path class="ln" d="M296.0,240 v5"/>
<text class="s m" x="296" y="260" text-anchor="middle">6</text>
<path class="ln" d="M378.0,240 v5"/>
<text class="s m" x="378" y="260" text-anchor="middle">8</text>
<path class="ln" d="M460.0,240 v5"/>
<text class="s m" x="460" y="260" text-anchor="middle">10</text>
<text class="s m" x="460" y="280" text-anchor="end">km along valley</text>
<text class="s m" x="42" y="178" text-anchor="end">10</text>
<text class="s m" x="42" y="88" text-anchor="end">20</text>
<text class="s m" x="14" y="22">°C</text>
</svg>
<figcaption>All the plausible curves pinch together at the three stations and fan out between and beyond them.</figcaption>
</figure>

We use this valley and these weather stations as running example. Starts with three stations. By end, it teaches everything we need.

## What “Distribution Over Functions” Actually Means

Phrase “distribution over functions” sounds dangerous. Here’s useful unpacking.

Start with single random variable. Gaussian distribution gives bell curve: some values more likely, some less. Now take two random variables — temperature at Station A and Station B. **Multivariate Gaussian** gives two-dimensional bell shape and encodes correlation. If Station A is warm, Station B is probably warm too. Same valley. Multivariate Gaussian captures that.

Now take three random variables — temperatures at A, B, and C. Same story in three dimensions. Multivariate Gaussian still works. Specify it with 3-element mean vector and 3×3 covariance matrix.

Now big leap. Imagine weather station at every point in valley — infinite locations. Then infinite random variables, one temperature per location. Need Gaussian distribution over all of them at once. That’s Gaussian Process. Infinite-dimensional extension of multivariate Gaussian. Pick any finite collection of locations, and temperatures there follow multivariate Gaussian distribution.

GP needs two pieces. **Mean function** m(x): expected temperature at location x before data (usually zero; let data speak). **Kernel function** k(x, x′): how correlated temperatures at two locations should be. Kernel holds interesting modeling decisions.

```text
f(x) ~ GP(m(x), k(x, x'))

Pick any finite set of locations x₁, x₂, ..., xₙ:
[f(x₁), f(x₂), ..., f(xₙ)] ~ Normal(μ, K)

where μᵢ = m(xᵢ)  and  Kᵢⱼ = k(xᵢ, xⱼ)
```

Regular regression says “answer is this line.” GP says “answer sits somewhere in this bundle of curves, with probabilities.” Every curve in bundle is function. GP assigns probabilities across bundle. That’s distribution over functions.

First read felt like clever math trick, not practical tool. Wrong. It works. Reason: kernel.

## The Kernel: Your Only Modeling Decision

In most machine learning, you choose architecture: layers, neurons, activation functions. In GP, choose **kernel** (covariance function). That’s core choice. Kernel encodes beliefs about function before data — smoothness, variation speed, repetition.

Kernel k(x, x′) takes two input locations, returns number for output correlation. If x and x′ are close and kernel returns large value, GP expects nearby points to have similar function values. Smooth functions. If kernel drops fast with distance, GP allows more wiggly behavior.

Back to valley: if temperature changes gradually over kilometers, use kernel where points a few hundred meters apart stay highly correlated, points 10 km apart are weakly correlated, and points 50 km apart are almost independent. That belief, written as function, is kernel.

### The RBF (Squared Exponential) Kernel

Common starting point. Formula: k(x, x′) = σ² exp(−||x − x′||² / 2l²). Correlation between two points decays like Gaussian bell curve with distance. Parameter l is **lengthscale** — it controls how far apart two points can be and still stay correlated. Short l means wiggly functions. Long l means gentle sweeping curves.

Functions from RBF kernel are infinitely differentiable — smoother than real physical processes. Sounds good. Can hurt in practice. RBF assumes world is *very* smooth; real data often isn’t. RBF-based GPs can produce unrealistically confident predictions between data points because they refuse to wiggle.

### The Matérn Kernel

Matérn family fixes over-smoothness by adding parameter ν, which controls how many times function is differentiable. Matérn-3/2 (ν = 3/2) gives once-differentiable functions — smooth, but corners allowed. Matérn-5/2 (ν = 5/2) gives twice-differentiable functions. As ν goes to infinity, Matérn converges to RBF.

In practice, Matérn-5/2 is default recommendation for most applications. Smooth enough for nice predictions. Rough enough to stay realistic. Remember one thing: **start with Matérn-5/2, not RBF.**

### The Periodic Kernel

Some functions repeat. Daily temperature cycles. Weekly sales patterns. Heart rhythms. Periodic kernel has form k(x, x′) = σ² exp(−2 sin²(π|x − x′|/p) / l²), where p is period. Two points exactly one period apart act like neighbors.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Random functions drawn from three kernels. RBF gives very smooth curves. Matern 3/2 gives rougher curves with corners. Periodic repeats the same shape every period p."><title>Random functions drawn from three kernels. RBF gives very smooth curves. Matern 3/2 gives rougher curves with corners. Periodic repeats the same shape every period p.</title><desc>Same random seed, three kernels: the kernel alone decides how smooth or repeating the functions are.</desc>
<path class="gr" d="M150,60 H460"/>
<path class="la" d="M150.0,51.7 L151.6,50.3 L153.1,49.0 L154.7,47.6 L156.2,46.4 L157.8,45.2 L159.3,44.1 L160.8,43.1 L162.4,42.2 L163.9,41.4 L165.5,40.7 L167.1,40.0 L168.6,39.6 L170.2,39.2 L171.7,38.9 L173.2,38.7 L174.8,38.6 L176.3,38.5 L177.9,38.7 L179.4,38.7 L181.0,38.9 L182.6,39.2 L184.1,39.5 L185.7,39.8 L187.2,40.1 L188.8,40.4 L190.3,40.8 L191.8,41.1 L193.4,41.4 L194.9,41.7 L196.5,41.9 L198.1,42.1 L199.6,42.3 L201.2,42.3 L202.7,42.4 L204.2,42.4 L205.8,42.3 L207.3,42.1 L208.9,41.9 L210.4,41.7 L212.0,41.4 L213.6,41.0 L215.1,40.6 L216.7,40.1 L218.2,39.7 L219.8,39.2 L221.3,38.7 L222.8,38.2 L224.4,37.7 L225.9,37.2 L227.5,36.8 L229.1,36.3 L230.6,35.9 L232.2,35.6 L233.7,35.2 L235.2,35.1 L236.8,34.9 L238.3,34.8 L239.9,34.7 L241.4,34.8 L243.0,35.0 L244.6,35.2 L246.1,35.5 L247.7,35.9 L249.2,36.4 L250.8,37.0 L252.3,37.6 L253.8,38.4 L255.4,39.2 L256.9,40.1 L258.5,41.1 L260.1,42.2 L261.6,43.3 L263.1,44.5 L264.7,45.7 L266.2,46.9 L267.8,48.2 L269.4,49.5 L270.9,50.9 L272.4,52.3 L274.0,53.6 L275.6,55.0 L277.1,56.3 L278.6,57.6 L280.2,58.9 L281.8,60.1 L283.3,61.3 L284.9,62.4 L286.4,63.4 L287.9,64.4 L289.5,65.3 L291.1,66.1 L292.6,66.8 L294.1,67.4 L295.7,67.9 L297.2,68.3 L298.8,68.6 L300.4,68.8 L301.9,68.9 L303.4,68.8 L305.0,68.8 L306.6,68.6 L308.1,68.3 L309.6,67.9 L311.2,67.5 L312.8,67.1 L314.3,66.6 L315.9,66.0 L317.4,65.5 L318.9,64.8 L320.5,64.2 L322.1,63.7 L323.6,63.1 L325.1,62.6 L326.7,62.0 L328.2,61.6 L329.8,61.1 L331.4,60.8 L332.9,60.5 L334.4,60.3 L336.0,60.1 L337.6,60.0 L339.1,60.1 L340.6,60.1 L342.2,60.2 L343.8,60.4 L345.3,60.7 L346.9,61.0 L348.4,61.4 L349.9,61.9 L351.5,62.4 L353.1,63.0 L354.6,63.6 L356.1,64.2 L357.7,64.9 L359.2,65.6 L360.8,66.4 L362.4,67.2 L363.9,67.9 L365.4,68.8 L367.0,69.6 L368.6,70.5 L370.1,71.4 L371.6,72.2 L373.2,73.1 L374.8,74.0 L376.3,75.0 L377.9,76.0 L379.4,76.9 L380.9,77.9 L382.5,78.9 L384.1,79.9 L385.6,80.9 L387.1,82.0 L388.7,83.0 L390.2,84.0 L391.8,85.0 L393.4,86.1 L394.9,87.1 L396.4,88.1 L398.0,89.0 L399.6,90.0 L401.1,90.9 L402.6,91.9 L404.2,92.7 L405.8,93.5 L407.3,94.3 L408.9,95.0 L410.4,95.6 L412.0,96.2 L413.5,96.7 L415.1,97.2 L416.6,97.5 L418.1,97.7 L419.7,97.9 L421.2,98.0 L422.8,98.0 L424.4,98.0 L425.9,97.8 L427.5,97.5 L429.0,97.2 L430.6,96.7 L432.1,96.2 L433.6,95.6 L435.2,94.9 L436.8,94.2 L438.3,93.4 L439.9,92.5 L441.4,91.6 L443.0,90.7 L444.5,89.7 L446.1,88.6 L447.6,87.5 L449.1,86.5 L450.7,85.4 L452.2,84.3 L453.8,83.2 L455.4,82.1 L456.9,81.0 L458.5,80.0 L460.0,78.9"/>
<text class="h" x="10" y="56">RBF</text>
<text class="s m" x="10" y="76">very smooth</text>
<path class="gr" d="M150,170 H460"/>
<path class="lw" d="M150.0,162.1 L151.6,159.7 L153.1,158.8 L154.7,157.3 L156.2,155.8 L157.8,155.1 L159.3,155.2 L160.8,156.1 L162.4,157.4 L163.9,158.0 L165.5,158.1 L167.1,157.8 L168.6,158.5 L170.2,160.4 L171.7,161.4 L173.2,161.5 L174.8,160.0 L176.3,157.7 L177.9,156.2 L179.4,154.3 L181.0,152.1 L182.6,150.1 L184.1,148.9 L185.7,148.1 L187.2,147.6 L188.8,146.8 L190.3,145.9 L191.8,144.3 L193.4,143.2 L194.9,142.2 L196.5,141.1 L198.1,140.8 L199.6,141.5 L201.2,141.9 L202.7,141.8 L204.2,141.9 L205.8,141.9 L207.3,142.4 L208.9,142.9 L210.4,143.8 L212.0,144.7 L213.6,145.0 L215.1,145.4 L216.7,145.3 L218.2,146.0 L219.8,147.0 L221.3,148.8 L222.8,150.9 L224.4,152.7 L225.9,154.5 L227.5,156.3 L229.1,157.1 L230.6,156.7 L232.2,157.0 L233.7,156.8 L235.2,157.6 L236.8,159.1 L238.3,160.6 L239.9,162.0 L241.4,163.8 L243.0,166.1 L244.6,168.2 L246.1,170.4 L247.7,172.8 L249.2,174.6 L250.8,175.4 L252.3,176.0 L253.8,176.4 L255.4,176.8 L256.9,177.4 L258.5,178.3 L260.1,179.7 L261.6,180.7 L263.1,181.4 L264.7,182.1 L266.2,182.5 L267.8,182.5 L269.4,181.4 L270.9,180.3 L272.4,179.6 L274.0,178.9 L275.6,178.8 L277.1,178.0 L278.6,176.4 L280.2,174.4 L281.8,172.7 L283.3,170.7 L284.9,168.2 L286.4,165.5 L287.9,163.3 L289.5,162.6 L291.1,161.7 L292.6,161.0 L294.1,161.0 L295.7,160.6 L297.2,160.0 L298.8,160.4 L300.4,161.0 L301.9,161.8 L303.4,162.0 L305.0,163.2 L306.6,164.8 L308.1,166.4 L309.6,166.9 L311.2,167.8 L312.8,170.6 L314.3,174.5 L315.9,177.8 L317.4,180.1 L318.9,180.8 L320.5,180.8 L322.1,181.3 L323.6,181.1 L325.1,180.8 L326.7,180.6 L328.2,180.4 L329.8,179.4 L331.4,178.8 L332.9,179.1 L334.4,179.5 L336.0,179.8 L337.6,180.6 L339.1,181.9 L340.6,182.9 L342.2,182.8 L343.8,182.0 L345.3,180.6 L346.9,178.5 L348.4,177.7 L349.9,178.3 L351.5,179.4 L353.1,181.2 L354.6,183.5 L356.1,185.6 L357.7,188.1 L359.2,190.7 L360.8,194.2 L362.4,198.1 L363.9,200.6 L365.4,202.8 L367.0,204.4 L368.6,205.1 L370.1,205.7 L371.6,205.8 L373.2,205.5 L374.8,204.6 L376.3,203.9 L377.9,204.1 L379.4,205.1 L380.9,206.2 L382.5,206.8 L384.1,207.2 L385.6,207.6 L387.1,208.0 L388.7,207.5 L390.2,207.0 L391.8,205.6 L393.4,204.7 L394.9,204.3 L396.4,203.4 L398.0,202.0 L399.6,201.0 L401.1,200.3 L402.6,199.9 L404.2,199.1 L405.8,197.7 L407.3,196.8 L408.9,195.7 L410.4,194.8 L412.0,194.0 L413.5,193.2 L415.1,192.7 L416.6,192.0 L418.1,190.9 L419.7,189.5 L421.2,187.5 L422.8,185.6 L424.4,184.9 L425.9,184.7 L427.5,184.5 L429.0,184.2 L430.6,183.5 L432.1,182.2 L433.6,180.9 L435.2,179.9 L436.8,179.6 L438.3,178.8 L439.9,178.1 L441.4,178.1 L443.0,179.0 L444.5,180.2 L446.1,180.2 L447.6,179.5 L449.1,179.7 L450.7,180.3 L452.2,180.5 L453.8,180.2 L455.4,179.6 L456.9,179.4 L458.5,179.0 L460.0,178.9"/>
<text class="h" x="10" y="166">Matérn-3/2</text>
<text class="s m" x="10" y="186">corners allowed</text>
<path class="gr" d="M150,280 H460"/>
<path class="lo" d="M150.0,271.5 L151.6,267.0 L153.1,264.1 L154.7,262.3 L156.2,261.6 L157.8,261.8 L159.3,262.6 L160.8,264.1 L162.4,266.2 L163.9,268.8 L165.5,271.9 L167.1,275.0 L168.6,278.2 L170.2,281.3 L171.7,284.0 L173.2,286.3 L174.8,287.9 L176.3,288.5 L177.9,288.1 L179.4,286.4 L181.0,283.4 L182.6,279.4 L184.1,274.8 L185.7,270.1 L187.2,265.8 L188.8,262.4 L190.3,260.3 L191.8,259.3 L193.4,259.6 L194.9,260.9 L196.5,263.0 L198.1,265.9 L199.6,269.6 L201.2,274.1 L202.7,279.3 L204.2,285.1 L205.8,291.5 L207.3,298.0 L208.9,304.3 L210.4,309.9 L212.0,314.4 L213.6,317.2 L215.1,318.0 L216.7,316.5 L218.2,312.8 L219.8,307.2 L221.3,300.1 L222.8,292.3 L224.4,284.5 L225.9,277.4 L227.5,271.5 L229.1,267.0 L230.6,264.0 L232.2,262.3 L233.7,261.6 L235.2,261.8 L236.8,262.6 L238.3,264.1 L239.9,266.2 L241.4,268.9 L243.0,271.9 L244.6,275.0 L246.1,278.3 L247.7,281.3 L249.2,284.0 L250.8,286.3 L252.3,287.9 L253.8,288.6 L255.4,288.1 L256.9,286.4 L258.5,283.4 L260.1,279.4 L261.6,274.8 L263.1,270.1 L264.7,265.8 L266.2,262.5 L267.8,260.3 L269.4,259.3 L270.9,259.6 L272.4,260.9 L274.0,263.0 L275.6,265.9 L277.1,269.6 L278.6,274.0 L280.2,279.2 L281.8,285.1 L283.3,291.4 L284.9,297.9 L286.4,304.3 L287.9,309.9 L289.5,314.4 L291.1,317.2 L292.6,318.0 L294.1,316.5 L295.7,312.8 L297.2,307.2 L298.8,300.1 L300.4,292.3 L301.9,284.5 L303.4,277.3 L305.0,271.5 L306.6,267.0 L308.1,264.0 L309.6,262.3 L311.2,261.6 L312.8,261.8 L314.3,262.6 L315.9,264.1 L317.4,266.2 L318.9,268.8 L320.5,271.8 L322.1,275.1 L323.6,278.2 L325.1,281.3 L326.7,284.0 L328.2,286.3 L329.8,287.8 L331.4,288.6 L332.9,288.1 L334.4,286.4 L336.0,283.4 L337.6,279.4 L339.1,274.8 L340.6,270.1 L342.2,265.8 L343.8,262.4 L345.3,260.2 L346.9,259.3 L348.4,259.6 L349.9,260.9 L351.5,263.0 L353.1,266.0 L354.6,269.6 L356.1,274.1 L357.7,279.3 L359.2,285.1 L360.8,291.5 L362.4,298.0 L363.9,304.2 L365.4,309.9 L367.0,314.4 L368.6,317.2 L370.1,318.0 L371.6,316.5 L373.2,312.8 L374.8,307.2 L376.3,300.1 L377.9,292.3 L379.4,284.5 L380.9,277.4 L382.5,271.5 L384.1,267.0 L385.6,264.0 L387.1,262.3 L388.7,261.6 L390.2,261.8 L391.8,262.6 L393.4,264.1 L394.9,266.2 L396.4,268.8 L398.0,271.8 L399.6,275.1 L401.1,278.2 L402.6,281.3 L404.2,284.0 L405.8,286.3 L407.3,287.9 L408.9,288.5 L410.4,288.1 L412.0,286.4 L413.5,283.4 L415.1,279.4 L416.6,274.8 L418.1,270.0 L419.7,265.8 L421.2,262.4 L422.8,260.3 L424.4,259.4 L425.9,259.6 L427.5,260.9 L429.0,263.0 L430.6,265.9 L432.1,269.6 L433.6,274.1 L435.2,279.3 L436.8,285.2 L438.3,291.4 L439.9,298.0 L441.4,304.3 L443.0,309.9 L444.5,314.4 L446.1,317.2 L447.6,318.0 L449.1,316.6 L450.7,312.8 L452.2,307.2 L453.8,300.1 L455.4,292.3 L456.9,284.5 L458.5,277.4 L460.0,271.5"/>
<text class="h" x="10" y="276">periodic</text>
<text class="s m" x="10" y="296">repeats every p</text>
<path class="lo" d="M150.0,336 H227.5 M150.0,330 v12 M227.5,330 v12"/>
<text class="s ok" x="235.5" y="341">p = one period</text>
</svg>
<figcaption>Same random seed, three kernels: the kernel alone decides how smooth or repeating the functions are.</figcaption>
</figure>

Now fun part: kernels combine. Add periodic kernel to Matérn kernel, get function with repeating seasonal pattern plus long-term trend. Multiply periodic kernel by RBF, get pattern that repeats but whose amplitude changes over time. Kernel composition lets GPs express complex structural beliefs — far more interpretable than stacking neural network layers.

Every kernel has hyperparameters: lengthscale, variance, period. Learn them from data by maximizing **marginal likelihood** — probability of observed data given kernel and hyperparameters, integrated over all possible functions. Elegant part of GP framework: model balances fit and complexity automatically. No separate validation set needed.

This elegance costs. We hit cost soon.

## GP Regression, Step by Step

Back to weather valley. Walk through exact GP prediction steps. No hand-waving.

We have three stations. Positions along valley (in km): x = [2, 5, 8]. Temperature readings: y = [18, 12, 20]. Choose Matérn-5/2 kernel with lengthscale l = 3 and variance σ² = 1, plus observation noise σ\_n² = 0.1 for thermometer imprecision.

First build **kernel matrix** K. This 3×3 matrix has entry Kᵢⱼ = k(xᵢ, xⱼ). Diagonal entries are k(x, x) = σ² = 1; each station is perfectly correlated with itself. Off-diagonal entries measure correlation for each station pair — stations 2 km apart get high value, stations 6 km apart get lower value. Add noise: K_noisy = K + σ\_n² I.

Now farmer asks about position x\* = 5.5, point between Stations B and C. Compute k\*, vector of correlations between x\* and each training station. Station B at x = 5 is closest, so its entry in k\* is largest.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Kernel matrix for stations at 2, 5 and 8 km with Matern 5/2, lengthscale 3, variance 1: diagonal 1, neighbors 3 km apart 0.524, stations 6 km apart 0.139. The vector k star for x star 5.5 is 0.433, 0.978, 0.624."><title>Kernel matrix for stations at 2, 5 and 8 km with Matern 5/2, lengthscale 3, variance 1: diagonal 1, neighbors 3 km apart 0.524, stations 6 km apart 0.139. The vector k star for x star 5.5 is 0.433, 0.978, 0.624.</title><desc>Correlation falls with distance: 1 on the diagonal, 0.524 at 3 km, 0.139 at 6 km; the new point 5.5 leans most on station B.</desc>
<text class="h" x="10" y="22">K: station vs station</text>
<text class="s m" x="102" y="48" text-anchor="middle">A 2</text>
<text class="s m" x="62" y="92" text-anchor="end">A 2</text>
<rect class="bxa" x="70" y="56" width="64" height="64"/>
<text class="mono" x="102" y="93" text-anchor="middle">1</text>
<rect class="bxo" x="134" y="56" width="64" height="64"/>
<text class="mono" x="166" y="93" text-anchor="middle">0.524</text>
<rect class="bx" x="198" y="56" width="64" height="64"/>
<text class="mono" x="230" y="93" text-anchor="middle">0.139</text>
<text class="s m" x="166" y="48" text-anchor="middle">B 5</text>
<text class="s m" x="62" y="156" text-anchor="end">B 5</text>
<rect class="bxo" x="70" y="120" width="64" height="64"/>
<text class="mono" x="102" y="157" text-anchor="middle">0.524</text>
<rect class="bxa" x="134" y="120" width="64" height="64"/>
<text class="mono" x="166" y="157" text-anchor="middle">1</text>
<rect class="bxo" x="198" y="120" width="64" height="64"/>
<text class="mono" x="230" y="157" text-anchor="middle">0.524</text>
<text class="s m" x="230" y="48" text-anchor="middle">C 8</text>
<text class="s m" x="62" y="220" text-anchor="end">C 8</text>
<rect class="bx" x="70" y="184" width="64" height="64"/>
<text class="mono" x="102" y="221" text-anchor="middle">0.139</text>
<rect class="bxo" x="134" y="184" width="64" height="64"/>
<text class="mono" x="166" y="221" text-anchor="middle">0.524</text>
<rect class="bxa" x="198" y="184" width="64" height="64"/>
<text class="mono" x="230" y="221" text-anchor="middle">1</text>
<text class="h" x="300" y="22">k*: x* = 5.5</text>
<rect class="bx" x="330" y="56" width="74" height="64"/>
<text class="mono" x="367" y="93" text-anchor="middle">0.433</text>
<text class="s m" x="418" y="92">3.5 km</text>
<rect class="bxo" x="330" y="120" width="74" height="64"/>
<text class="mono" x="367" y="157" text-anchor="middle">0.978</text>
<text class="s m" x="418" y="156">0.5 km</text>
<rect class="bx" x="330" y="184" width="74" height="64"/>
<text class="mono" x="367" y="221" text-anchor="middle">0.624</text>
<text class="s m" x="418" y="220">2.5 km</text>
<text class="s m" x="10" y="282">Matérn-5/2, l = 3, σ² = 1, σ²ₙ = 0.1, mean 0:</text>
<text class="s mono ac" x="10" y="304">μ* = k*ᵀ(K + 0.1 I)⁻¹ y ≈ 13.1 °C</text>
<text class="s mono ok" x="10" y="324">σ²* ≈ 0.10: close to B, so small</text>
</svg>
<figcaption>Correlation falls with distance: 1 on the diagonal, 0.524 at 3 km, 0.139 at 6 km; the new point 5.5 leans most on station B.</figcaption>
</figure>

Predictive mean — best temperature guess — comes from this formula:

```text
μ* = k*ᵀ (K + σ²ₙ I)⁻¹ y
```

Read right to left. Take training temperatures y. Weight them by how “important” each station is; matrix inverse does that. Then combine those weights with how correlated x\* is with each station. Stations close to x\* and carrying non-redundant information get most weight. Result: single number, predicted temperature.

Predictive variance — uncertainty — comes from this:

```text
σ²* = k** − k*ᵀ (K + σ²ₙ I)⁻¹ k*
```

Start with prior variance k\*\* — how uncertain we were before data. Then subtract variance reduction from training data. Near station, reduction is large and uncertainty is small. Far from any station, reduction is small and uncertainty is large. That behavior makes GPs useful for decision-making: model tells you where it knows things and where it’s guessing.

Entire posterior — updated GP after data — is itself GP. That means we can predict at any number of new locations and get full multivariate Gaussian distribution over all of them. Predictions at nearby locations are correlated, so uncertainty band stays smooth and continuous, not jagged mess of independent error bars.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

# Our three weather stations
X_train = np.array([[2], [5], [8]])
y_train = np.array([18, 12, 20])

# Matérn-5/2 kernel + noise term
kernel = Matern(nu=2.5, length_scale=3.0) + WhiteKernel(noise_level=0.1)
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
gp.fit(X_train, y_train)

# Predict across the valley
X_test = np.linspace(0, 10, 200).reshape(-1, 1)
y_pred, y_std = gp.predict(X_test, return_std=True)

# y_pred[i]  = predicted temperature at X_test[i]
# y_std[i]   = uncertainty (one standard deviation)
# Near stations: y_std is small.  Far from stations: y_std grows.
```

That code is whole thing. Fit three points. Get predictions with uncertainty everywhere. No architecture selection, no training epochs, no learning rate. Kernel is model.

## GP Classification

So far we predict continuous temperatures. What if weather stations recorded something binary — whether it rained (1) or not (0) at each location? We still want probability of rain at farmer’s field, with uncertainty.

Problem: Gaussian distribution lives on real numbers, from −∞ to +∞. Probabilities live between 0 and 1. Need bridge.

GP classification introduces **latent function** f(x) with GP prior — it can take any real value. Then push f(x) through **squashing function** (sigmoid or probit, Gaussian CDF) to get probability: p(rain | x) = σ(f(x)). If latent function is large and positive at location x, rain probability is high. If it’s large and negative, probability is low. If it’s near zero, uncertainty stays high.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: a latent function f of x that can take any real value, crossing zero. Bottom: the sigmoid of f, a rain probability between 0 and 1 that is high where f is large and near 0.5 where f is near zero."><title>Top: a latent function f of x that can take any real value, crossing zero. Bottom: the sigmoid of f, a rain probability between 0 and 1 that is high where f is large and near 0.5 where f is near zero.</title><desc>The latent f can be any number; squashing it gives a probability: big f means rain is likely, f near 0 means unsure.</desc>
<defs><marker id="b1304da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="10" y="22">latent f(x): any real number</text>
<path class="gr" d="M50,90 H460"/>
<path class="la" d="M50.0,119.4 L53.4,115.2 L56.8,111.0 L60.2,106.8 L63.7,102.7 L67.1,98.6 L70.5,94.7 L73.9,90.9 L77.3,87.3 L80.8,83.9 L84.2,80.8 L87.6,78.0 L91.0,75.3 L94.4,72.9 L97.8,70.8 L101.2,68.8 L104.7,67.1 L108.1,65.5 L111.5,64.0 L114.9,62.6 L118.3,61.3 L121.8,60.1 L125.2,58.8 L128.6,57.5 L132.0,56.2 L135.4,54.9 L138.8,53.4 L142.2,52.0 L145.7,50.4 L149.1,48.8 L152.5,47.1 L155.9,45.5 L159.3,43.8 L162.8,42.2 L166.2,40.7 L169.6,39.3 L173.0,38.0 L176.4,37.0 L179.8,36.2 L183.2,35.7 L186.7,35.5 L190.1,35.7 L193.5,36.3 L196.9,37.2 L200.3,38.6 L203.8,40.3 L207.2,42.5 L210.6,45.1 L214.0,48.0 L217.4,51.3 L220.8,54.9 L224.2,58.8 L227.7,62.9 L231.1,67.2 L234.5,71.6 L237.9,76.0 L241.3,80.5 L244.8,84.9 L248.2,89.3 L251.6,93.5 L255.0,97.5 L258.4,101.3 L261.8,104.8 L265.2,108.1 L268.7,111.1 L272.1,113.8 L275.5,116.3 L278.9,118.4 L282.3,120.3 L285.8,121.9 L289.2,123.3 L292.6,124.5 L296.0,125.5 L299.4,126.4 L302.8,127.2 L306.2,127.9 L309.7,128.6 L313.1,129.3 L316.5,130.0 L319.9,130.8 L323.3,131.6 L326.8,132.4 L330.2,133.3 L333.6,134.2 L337.0,135.1 L340.4,136.1 L343.8,137.0 L347.2,137.9 L350.7,138.7 L354.1,139.3 L357.5,139.8 L360.9,140.1 L364.3,140.2 L367.8,139.9 L371.2,139.4 L374.6,138.5 L378.0,137.3 L381.4,135.7 L384.8,133.7 L388.2,131.3 L391.7,128.6 L395.1,125.5 L398.5,122.0 L401.9,118.3 L405.3,114.3 L408.8,110.0 L412.2,105.6 L415.6,101.1 L419.0,96.5 L422.4,91.9 L425.8,87.3 L429.2,82.8 L432.7,78.5 L436.1,74.3 L439.5,70.4 L442.9,66.8 L446.3,63.4 L449.8,60.4 L453.2,57.7 L456.6,55.3 L460.0,53.2"/>
<text class="s m" x="44" y="94" text-anchor="end">0</text>
<path class="ln" d="M240,152 V172" marker-end="url(#b1304da)"/>
<text class="s mono m" x="250" y="164">σ( · )</text>
<text class="s" x="10" y="196">p(rain | x) = σ(f(x)): 0 to 1</text>
<path class="gr" d="M50,300 H460 M50,210 H460"/>
<path class="gr dash" d="M50,255.0 H460"/>
<path class="lo" d="M50.0,283.1 L53.4,280.1 L56.8,276.7 L60.2,272.9 L63.7,268.8 L67.1,264.5 L70.5,260.2 L73.9,256.0 L77.3,252.0 L80.8,248.2 L84.2,244.9 L87.6,241.8 L91.0,239.2 L94.4,236.9 L97.8,234.9 L101.2,233.2 L104.7,231.7 L108.1,230.4 L111.5,229.3 L114.9,228.3 L118.3,227.3 L121.8,226.5 L125.2,225.6 L128.6,224.8 L132.0,224.0 L135.4,223.3 L138.8,222.5 L142.2,221.7 L145.7,220.9 L149.1,220.2 L152.5,219.4 L155.9,218.8 L159.3,218.1 L162.8,217.6 L166.2,217.0 L169.6,216.6 L173.0,216.2 L176.4,215.9 L179.8,215.7 L183.2,215.6 L186.7,215.5 L190.1,215.6 L193.5,215.7 L196.9,216.0 L200.3,216.4 L203.8,216.9 L207.2,217.7 L210.6,218.6 L214.0,219.8 L217.4,221.4 L220.8,223.3 L224.2,225.6 L227.7,228.5 L231.1,231.8 L234.5,235.6 L237.9,239.9 L241.3,244.5 L244.8,249.3 L248.2,254.2 L251.6,258.9 L255.0,263.3 L258.4,267.4 L261.8,271.0 L265.2,274.1 L268.7,276.8 L272.1,279.0 L275.5,280.9 L278.9,282.5 L282.3,283.8 L285.8,284.8 L289.2,285.7 L292.6,286.4 L296.0,287.0 L299.4,287.4 L302.8,287.9 L306.2,288.3 L309.7,288.6 L313.1,289.0 L316.5,289.3 L319.9,289.6 L323.3,290.0 L326.8,290.4 L330.2,290.7 L333.6,291.1 L337.0,291.5 L340.4,291.8 L343.8,292.2 L347.2,292.5 L350.7,292.7 L354.1,293.0 L357.5,293.1 L360.9,293.2 L364.3,293.2 L367.8,293.2 L371.2,293.0 L374.6,292.7 L378.0,292.3 L381.4,291.7 L384.8,290.9 L388.2,289.9 L391.7,288.6 L395.1,286.9 L398.5,284.9 L401.9,282.4 L405.3,279.4 L408.8,275.8 L412.2,271.7 L415.6,267.2 L419.0,262.3 L422.4,257.1 L425.8,252.0 L429.2,247.0 L432.7,242.4 L436.1,238.2 L439.5,234.6 L442.9,231.5 L446.3,228.8 L449.8,226.7 L453.2,224.9 L456.6,223.5 L460.0,222.3"/>
<text class="s m" x="44" y="214" text-anchor="end">1</text>
<text class="s m" x="44" y="259" text-anchor="end">0.5</text>
<text class="s m" x="44" y="304" text-anchor="end">0</text>
</svg>
<figcaption>The latent f can be any number; squashing it gives a probability: big f means rain is likely, f near 0 means unsure.</figcaption>
</figure>

Catch is real. In GP regression, Gaussian likelihood works nicely with Gaussian prior — posterior is available in closed form. In classification, likelihood is Bernoulli, not Gaussian, and posterior is no longer tractable. Need approximation.

Two main approximation strategies: **Laplace approximation** (find posterior mode, fit Gaussian around it — fast but sometimes inaccurate) and **Expectation Propagation** (iteratively refine Gaussian approximation to each likelihood term — slower but more accurate). Variational inference is third option and grows popular because it scales better.

My intuition here is still forming. In practice, Laplace approximation works fine for well-separated classes. If decision boundary is subtle, Expectation Propagation often gives better calibrated uncertainties.

## The O(n³) Problem and Sparse GPs

Here elegance of GPs hits reality. Prediction formula has (K + σ²I)⁻¹ in it — inverse of n×n matrix, where n is number of training points. Matrix inversion is O(n³) in time and O(n²) in memory. For three weather stations, trivial. For 1,000 stations, under a second. For 10,000 stations, minutes. For 100,000, impractical on most hardware.

Concrete scale: if CPU can do about 10 billion floating-point operations per second, inverting 10,000×10,000 matrix takes around 100 seconds. 100,000×100,000 matrix? About 100,000 seconds — more than a day. Cubic scaling is brutal.

Main fix is **sparse GPs with inducing points**. Idea: do not use all n training points to define GP posterior. Pick small set of m points (**inducing points** or pseudo-inputs, where m is much smaller than n) and approximate full GP with those points. Think of m “summary stations” in valley that capture essential behavior of all n stations.

Inducing points do not have to be actual data points. Their locations and associated function values are *learned* during optimization, usually by maximizing variational lower bound on marginal likelihood (formalized by Titsias in 2009). Cost drops from O(n³) to O(nm²) — huge improvement when m is 500 and n is 100,000.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Time to invert at 10 billion operations per second, log scale. Full GP with 10,000 points: 10 to the 12 operations, about 100 seconds. Full GP with 100,000 points: 10 to the 15, about 100,000 seconds, more than a day. Sparse GP with 100,000 points and 500 inducing points: n m squared is 2.5 times 10 to the 10, about 2.5 seconds."><title>Time to invert at 10 billion operations per second, log scale. Full GP with 10,000 points: 10 to the 12 operations, about 100 seconds. Full GP with 100,000 points: 10 to the 15, about 100,000 seconds, more than a day. Sparse GP with 100,000 points and 500 inducing points: n m squared is 2.5 times 10 to the 10, about 2.5 seconds.</title><desc>Ten times more data means a thousand times more work for a full GP; 500 inducing points bring 100,000 points back to seconds.</desc>
<text class="h" x="10" y="22">cost at 10¹⁰ ops per second (log scale)</text>
<text class="s" x="10" y="68">full, n=10k</text>
<text class="s mono m" x="10" y="86">n³ = 10¹²</text>
<rect class="bxw" x="170" y="50" width="140" height="40"/>
<text class="s wa" x="302" y="75" text-anchor="end">≈ 100 s</text>
<text class="s" x="10" y="130">full, n=100k</text>
<text class="s mono m" x="10" y="148">n³ = 10¹⁵</text>
<rect class="bxw" x="170" y="112" width="280" height="40"/>
<text class="s wa" x="442" y="137" text-anchor="end">&gt; 1 day</text>
<text class="s" x="10" y="192">sparse, m=500</text>
<text class="s mono m" x="10" y="210">nm² = 2.5·10¹⁰</text>
<rect class="bxo" x="170" y="174" width="65.2372" height="40"/>
<text class="s ok" x="243.237" y="199">≈ 2.5 s</text>
<path class="ln" d="M170,240 H450"/>
<path class="ln" d="M170.0,240 v5"/>
<text class="s m" x="170" y="262" text-anchor="middle">0.1 s</text>
<path class="ln" d="M263.3,240 v5"/>
<text class="s m" x="263.333" y="262" text-anchor="middle">10 s</text>
<path class="ln" d="M356.7,240 v5"/>
<text class="s m" x="356.667" y="262" text-anchor="middle">1000 s</text>
<path class="ln" d="M450.0,240 v5"/>
<text class="s m" x="450" y="262" text-anchor="middle">10⁵ s</text>
</svg>
<figcaption>Ten times more data means a thousand times more work for a full GP; 500 inducing points bring 100,000 points back to seconds.</figcaption>
</figure>

Second approach is **Random Fourier Features**. Insight: certain kernels (RBF, Matérn) can be approximated by random trigonometric features. Once you compute these features, GP reduces to Bayesian linear regression, which is O(nd²) where d is number of features. Trade kernel fidelity for speed.

In practice, **GPyTorch** (built on PyTorch) and **GPflow** (built on TensorFlow) make sparse GPs and GPU-accelerated inference accessible. GPyTorch especially pushed GP inference to datasets with hundreds of thousands of points using inducing points, conjugate gradients, and GPU parallelism. Not magic — approximation loses some fidelity, especially in uncertainty estimates — but for most practical work, it works well.

First time I saw sparse GP fit 50,000 points in under minute and produce sensible uncertainty bands, surprise hit. Approximation loss was much smaller than expected. But edge cases exist — multi-modal functions, data with sharp transitions — where inducing point approximation can miss structure. Good engineering, not free lunch.

## Bayesian Optimization: Searching Smartly

Here GPs earn keep in modern ML practice. Not as standalone regression model — neural networks largely took that market — but as engine inside **Bayesian Optimization**.

Problem: function is expensive to evaluate. Training deep neural network with specific hyperparameters takes 4 hours. Running physics simulation takes 6 hours. Synthesizing candidate molecule in wet lab takes week. You want input that maximizes or minimizes function, and 10,000 evaluations are impossible. Maybe 50 are affordable.

Grid search divides space into regular grid and evaluates every point. For 5 hyperparameters with 10 values each, that’s 100,000 evaluations — at 4 hours each, roughly 45 years. Random search is better; it doesn’t waste evaluations on unimportant dimensions. But it does not learn from past evaluations. Each new trial is as uninformed as first.

Bayesian Optimization learns. It keeps **surrogate model** — cheap approximation of expensive function — and uses it to choose next evaluation. Surrogate is usually GP because GPs give exact thing we need: predicted function value at any point plus uncertainty estimate showing how much we might learn there.

Loop looks like this. Start with few initial evaluations, often random. Fit GP to those evaluations. Ask: “given what I know so far, where should I evaluate next to make most progress?” **Acquisition function** answers that. We maximize it over cheap GP surrogate instead of expensive real function. Then evaluate real function at recommended point, add result to data, update GP, repeat.

Back to valley analogy: imagine drilling for water, each bore hole costs $10,000. After three holes, GP tells you where water is likely (high predicted value) and where uncertainty is high (high variance). Acquisition function combines both signals to choose fourth drilling location. After 20 strategic holes, you find water table’s peak — something random drilling might need 200 holes to reach.

## Acquisition Functions: Where to Look Next

Acquisition function is decision engine of Bayesian Optimization. It takes GP’s posterior — mean prediction μ(x) and uncertainty σ(x) at every point — and produces single score for each candidate location. Highest score marks next evaluation.

Every acquisition function faces same tension: **exploitation** — evaluate where GP predicts good values — versus **exploration** — evaluate where GP is uncertain, because something better may hide there. Lean too hard toward exploitation, get stuck in local optimum. Lean too hard toward exploration, waste evaluations on irrelevant regions.

### Expected Improvement (EI)

Most popular acquisition function. Good default. EI asks: “If I evaluate at point x, how much improvement over current best result do I *expect*?” Expectation is taken over GP’s posterior distribution at x.

Use drilling analogy. Best hole so far hit water at depth 15 meters. At new candidate location, GP predicts mean 13 meters with standard deviation 5 meters. True depth still has reasonable chance to exceed 15; bell curve stretches well past it. EI computes average over all ways this point could beat 15, weighted by probability. If mean is below 15 but uncertainty is large, expected improvement can still be significant. Lucky hit possible. That’s how EI balances exploitation and exploration.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Normal curve for a new drilling spot: mean 13 meters, standard deviation 5. The best so far is 15 meters. The tail above 15, about 34 percent of the curve, is the chance to improve; expected improvement is about 1.15 meters."><title>Normal curve for a new drilling spot: mean 13 meters, standard deviation 5. The best so far is 15 meters. The tail above 15, about 34 percent of the curve, is the chance to improve; expected improvement is about 1.15 meters.</title><desc>Even with a mean below the best, the wide curve has a fat tail past 15 m, so the expected improvement is not zero.</desc>
<path class="fo" opacity="0.3" d="M278.0,60.1 L281.0,62.6 L284.1,65.3 L287.1,68.3 L290.1,71.4 L293.2,74.7 L296.2,78.1 L299.2,81.6 L302.3,85.3 L305.3,89.0 L308.3,92.9 L311.4,96.8 L314.4,100.7 L317.4,104.7 L320.5,108.7 L323.5,112.6 L326.5,116.6 L329.6,120.5 L332.6,124.4 L335.6,128.3 L338.7,132.0 L341.7,135.7 L344.7,139.3 L347.8,142.8 L350.8,146.2 L353.8,149.5 L356.9,152.7 L359.9,155.8 L362.9,158.7 L366.0,161.6 L369.0,164.3 L372.0,166.8 L375.1,169.3 L378.1,171.6 L381.1,173.8 L384.2,175.8 L387.2,177.8 L390.2,179.6 L393.3,181.3 L396.3,182.9 L399.3,184.4 L402.4,185.8 L405.4,187.1 L408.4,188.3 L411.5,189.4 L414.5,190.4 L417.5,191.4 L420.6,192.2 L423.6,193.0 L426.6,193.7 L429.7,194.4 L432.7,195.0 L435.7,195.5 L438.8,196.0 L441.8,196.4 L444.8,196.8 L447.9,197.2 L450.9,197.5 L453.9,197.8 L457.0,198.1 L460.0,198.3 L460.0,200.0 L278.0,200.0 Z"/>
<path class="la" d="M40.0,198.3 L43.0,198.1 L46.0,197.8 L49.0,197.5 L52.0,197.2 L55.0,196.9 L58.0,196.5 L61.0,196.0 L64.0,195.6 L67.0,195.0 L70.0,194.4 L73.0,193.8 L76.0,193.1 L79.0,192.3 L82.0,191.5 L85.0,190.6 L88.0,189.6 L91.0,188.5 L94.0,187.3 L97.0,186.1 L100.0,184.7 L103.0,183.3 L106.0,181.7 L109.0,180.1 L112.0,178.3 L115.0,176.4 L118.0,174.4 L121.0,172.3 L124.0,170.0 L127.0,167.6 L130.0,165.1 L133.0,162.5 L136.0,159.7 L139.0,156.9 L142.0,153.9 L145.0,150.8 L148.0,147.6 L151.0,144.2 L154.0,140.8 L157.0,137.3 L160.0,133.7 L163.0,130.0 L166.0,126.2 L169.0,122.4 L172.0,118.5 L175.0,114.6 L178.0,110.7 L181.0,106.7 L184.0,102.8 L187.0,98.9 L190.0,95.0 L193.0,91.2 L196.0,87.4 L199.0,83.7 L202.0,80.2 L205.0,76.7 L208.0,73.4 L211.0,70.2 L214.0,67.2 L217.0,64.3 L220.0,61.7 L223.0,59.3 L226.0,57.1 L229.0,55.1 L232.0,53.3 L235.0,51.8 L238.0,50.6 L241.0,49.6 L244.0,49.0 L247.0,48.5 L250.0,48.4 L253.0,48.5 L256.0,49.0 L259.0,49.6 L262.0,50.6 L265.0,51.8 L268.0,53.3 L271.0,55.1 L274.0,57.1 L277.0,59.3 L280.0,61.7 L283.0,64.3 L286.0,67.2 L289.0,70.2 L292.0,73.4 L295.0,76.7 L298.0,80.2 L301.0,83.7 L304.0,87.4 L307.0,91.2 L310.0,95.0 L313.0,98.9 L316.0,102.8 L319.0,106.7 L322.0,110.7 L325.0,114.6 L328.0,118.5 L331.0,122.4 L334.0,126.2 L337.0,130.0 L340.0,133.7 L343.0,137.3 L346.0,140.8 L349.0,144.2 L352.0,147.6 L355.0,150.8 L358.0,153.9 L361.0,156.9 L364.0,159.7 L367.0,162.5 L370.0,165.1 L373.0,167.6 L376.0,170.0 L379.0,172.3 L382.0,174.4 L385.0,176.4 L388.0,178.3 L391.0,180.1 L394.0,181.7 L397.0,183.3 L400.0,184.7 L403.0,186.1 L406.0,187.3 L409.0,188.5 L412.0,189.6 L415.0,190.6 L418.0,191.5 L421.0,192.3 L424.0,193.1 L427.0,193.8 L430.0,194.4 L433.0,195.0 L436.0,195.6 L439.0,196.0 L442.0,196.5 L445.0,196.9 L448.0,197.2 L451.0,197.5 L454.0,197.8 L457.0,198.1 L460.0,198.3"/>
<path class="ln" d="M40,200 H460"/>
<path class="ln" d="M68.0,200 v5"/>
<text class="s m" x="68" y="220" text-anchor="middle">0</text>
<path class="ln" d="M138.0,200 v5"/>
<text class="s m" x="138" y="220" text-anchor="middle">5</text>
<path class="ln" d="M208.0,200 v5"/>
<text class="s m" x="208" y="220" text-anchor="middle">10</text>
<path class="ln" d="M278.0,200 v5"/>
<text class="s m" x="278" y="220" text-anchor="middle">15</text>
<path class="ln" d="M348.0,200 v5"/>
<text class="s m" x="348" y="220" text-anchor="middle">20</text>
<path class="ln" d="M418.0,200 v5"/>
<text class="s m" x="418" y="220" text-anchor="middle">25</text>
<text class="s m" x="460" y="240" text-anchor="end">meters</text>
<path class="lw dash" d="M278.0,40 V200"/>
<text class="s wa" x="284" y="36">best so far: 15</text>
<path class="ln dash" d="M250.0,48.4 V200"/>
<text class="s ac" x="244" y="40.4019" text-anchor="end">mean 13, sd 5</text>
<text class="s ok" x="348" y="170" text-anchor="middle">34%</text>
<text class="s mono ok" x="10" y="262">P(depth &gt; 15) ≈ 0.34</text>
<text class="s mono" x="10" y="282">EI = (13−15)·Φ(−0.4) + 5·φ(−0.4) ≈ 1.15 m</text>
</svg>
<figcaption>Even with a mean below the best, the wide curve has a fat tail past 15 m, so the expected improvement is not zero.</figcaption>
</figure>

EI has closed-form solution involving Gaussian PDF and CDF, so computation stays fast. In practice, it works well in about 80% of tuning problems without fiddling.

### Upper Confidence Bound (UCB)

UCB takes direct approach: UCB(x) = μ(x) + κσ(x). Predicted mean plus multiple of uncertainty. Parameter κ is knob. Set κ high, acquisition function favors uncertain regions — exploration. Set κ low, it favors regions where mean is already high — exploitation.

I like UCB because exploration-exploitation tradeoff is explicit and tunable. Early in search, crank κ up to 2 or 3 for broad exploration. Late with little budget left, drop it to 0.5 and refine around best region. EI doesn’t give that dial.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two candidate points. A has mean 10 and sigma 1, B has mean 8 and sigma 3. With kappa 0.5, UCB is 10.5 for A and 9.5 for B, so A wins. With kappa 3, UCB is 13 for A and 17 for B, so B wins."><title>Two candidate points. A has mean 10 and sigma 1, B has mean 8 and sigma 3. With kappa 0.5, UCB is 10.5 for A and 9.5 for B, so A wins. With kappa 3, UCB is 13 for A and 17 for B, so B wins.</title><desc>Same two points, different κ: a small κ picks the safe high mean, a large κ picks the uncertain one.</desc>
<path class="ln" d="M60,250 H460"/>
<text class="s m" x="52" y="254" text-anchor="end">0</text>
<path class="ln" d="M56,250.0 h4"/>
<text class="s m" x="52" y="199" text-anchor="end">5</text>
<path class="ln" d="M56,195.0 h4"/>
<text class="s m" x="52" y="144" text-anchor="end">10</text>
<path class="ln" d="M56,140.0 h4"/>
<text class="s m" x="52" y="89" text-anchor="end">15</text>
<path class="ln" d="M56,85.0 h4"/>
<text class="h mono" x="10" y="22">UCB = μ + κσ</text>
<text class="s" x="160" y="278" text-anchor="middle">κ = 0.5</text>
<rect class="bxa" x="114" y="140" width="32" height="110"/>
<rect class="bxo" x="114" y="134.5" width="32" height="5.5"/>
<text class="s ok" x="130" y="128.5" text-anchor="middle">10.5</text>
<text class="s" x="130" y="244" text-anchor="middle">A</text>
<rect class="bxa" x="174" y="162" width="32" height="88"/>
<rect class="bx" x="174" y="145.5" width="32" height="16.5"/>
<text class="s m" x="190" y="139.5" text-anchor="middle">9.5</text>
<text class="s" x="190" y="244" text-anchor="middle">B</text>
<text class="s" x="370" y="278" text-anchor="middle">κ = 3</text>
<rect class="bxa" x="324" y="140" width="32" height="110"/>
<rect class="bx" x="324" y="107" width="32" height="33"/>
<text class="s m" x="340" y="101" text-anchor="middle">13</text>
<text class="s" x="340" y="244" text-anchor="middle">A</text>
<rect class="bxa" x="384" y="162" width="32" height="88"/>
<rect class="bxo" x="384" y="63" width="32" height="99"/>
<text class="s ok" x="400" y="57" text-anchor="middle">17</text>
<text class="s" x="400" y="244" text-anchor="middle">B</text>
<text class="s m" x="250" y="48" text-anchor="middle">A: μ 10, σ 1</text>
<text class="s m" x="250" y="66" text-anchor="middle">B: μ 8, σ 3</text>
<text class="s ac" x="250" y="92" text-anchor="middle">low box: μ</text>
<text class="s m" x="250" y="110" text-anchor="middle">top box: κσ</text>
</svg>
<figcaption>Same two points, different κ: a small κ picks the safe high mean, a large κ picks the uncertain one.</figcaption>
</figure>

### Probability of Improvement (PI)

PI asks: “What is probability that this point beats current best?” Simplest of three, but flaw is famous: too greedy. PI treats point that beats current best by 0.001 same as point that beats it by 10. It chases high-probability, low-magnitude improvements and tends to get stuck near current best. Rarely right choice when budget matters.

For most hyperparameter tuning: start with EI. If you suspect multiple good regions in search space, switch to UCB with moderate κ. PI exists for theoretical completeness. Reach for it last.

### BO for Hyperparameter Tuning: A Worked Example

Now practice. We tune XGBoost classifier with Bayesian Optimization using Optuna. Optuna’s default surrogate is **Tree-structured Parzen Estimator** (TPE), not GP — TPE handles mixed continuous/categorical spaces better than GPs do, so it is practical default. Core idea stays same: surrogate model guides search.

```python
import optuna
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

X, y = make_classification(n_samples=1000, n_features=20, random_state=42)

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3,
                                             log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5,
                                                1.0),
    }
    clf = XGBClassifier(**params, eval_metric='logloss', random_state=42)
    return cross_val_score(clf, X, y, cv=5, scoring='accuracy').mean()

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)
```

Each of those 50 trials uses all previous trials. Optuna builds surrogate, chooses most promising hyperparameter combination, evaluates it, updates. Fifty intelligent trials often beat 500 random ones. Power of Bayesian Optimization — not faster single evaluations, but far fewer wasted evaluations.

For GP-based BO specifically, say when search space is purely continuous, **BoTorch** (Meta’s library built on GPyTorch) gives full control over GP surrogate and acquisition function. Setup is more complex, but it is tool of choice for research and custom optimization problems.

## Multi-Fidelity Bayesian Optimization

One more problem remains. Even if Bayesian Optimization chooses evaluation points intelligently, each evaluation may still take hours. Training neural network for 100 epochs is slow. Training it for 5 epochs? Fast. Gives rough estimate of how those hyperparameters will perform.

Multi-fidelity Bayesian Optimization uses that idea: do not always evaluate full expensive function. Use cheap low-fidelity approximations — fewer epochs, less data, lower resolution — to kill bad candidates fast. Save expensive high-fidelity evaluations for promising ones.

Most influential algorithm here is **Hyperband**, which runs multiple rounds of **Successive Halving**. Start with many hyperparameter configurations, each given tiny resource budget, say 1 epoch. Evaluate all. Throw away worst half. Double budget for survivors. Repeat until one remains. Hyperband runs several of these races with different starting configurations and budget allocations, automatically balancing many cheap evaluations against few expensive ones.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Successive halving: 8 configs get 1 epoch each, the best 4 get 2 epochs, the best 2 get 4 epochs, the last one gets 8 epochs. Each round spends 8 epochs in total."><title>Successive halving: 8 configs get 1 epoch each, the best 4 get 2 epochs, the best 2 get 4 epochs, the last one gets 8 epochs. Each round spends 8 epochs in total.</title><desc>Each round keeps the better half and doubles its budget, so bad configs die cheap and the winner gets the full run.</desc>
<text class="s m" x="10" y="22">round</text>
<text class="s m" x="140" y="22">one bar = one config, width = epochs</text>
<text class="h" x="10" y="62">1</text>
<text class="s mono" x="36" y="62">8 × 1 ep</text>
<rect class="bxa" x="141" y="40" width="36" height="30" rx="3"/>
<rect class="bxa" x="179" y="40" width="36" height="30" rx="3"/>
<rect class="bxa" x="217" y="40" width="36" height="30" rx="3"/>
<rect class="bxa" x="255" y="40" width="36" height="30" rx="3"/>
<rect class="bxa" x="293" y="40" width="36" height="30" rx="3"/>
<rect class="bxa" x="331" y="40" width="36" height="30" rx="3"/>
<rect class="bxa" x="369" y="40" width="36" height="30" rx="3"/>
<rect class="bxa" x="407" y="40" width="36" height="30" rx="3"/>
<text class="s wa" x="462" y="86" text-anchor="end">drop worst half</text>
<text class="h" x="10" y="118">2</text>
<text class="s mono" x="36" y="118">4 × 2 ep</text>
<rect class="bxa" x="141" y="96" width="74" height="30" rx="3"/>
<rect class="bxa" x="217" y="96" width="74" height="30" rx="3"/>
<rect class="bxa" x="293" y="96" width="74" height="30" rx="3"/>
<rect class="bxa" x="369" y="96" width="74" height="30" rx="3"/>
<text class="s wa" x="462" y="142" text-anchor="end">drop worst half</text>
<text class="h" x="10" y="174">3</text>
<text class="s mono" x="36" y="174">2 × 4 ep</text>
<rect class="bxa" x="141" y="152" width="150" height="30" rx="3"/>
<rect class="bxa" x="293" y="152" width="150" height="30" rx="3"/>
<text class="s wa" x="462" y="198" text-anchor="end">drop worst half</text>
<text class="h" x="10" y="230">4</text>
<text class="s mono" x="36" y="230">1 × 8 ep</text>
<rect class="bxo" x="141" y="208" width="302" height="30" rx="3"/>
<text class="s m" x="240" y="284" text-anchor="middle">every round costs 8 epochs in total</text>
</svg>
<figcaption>Each round keeps the better half and doubles its budget, so bad configs die cheap and the winner gets the full run.</figcaption>
</figure>

**BOHB** (Bayesian Optimization + HyperBand) combines Hyperband’s resource allocation with TPE surrogate for choosing *which* configurations to try. Instead of picking configurations randomly, as vanilla Hyperband does, BOHB uses surrogate model to propose configurations more likely to be good. It gets sample efficiency of Bayesian Optimization and resource efficiency of early stopping.

This matters because it changes economics of hyperparameter tuning. Without multi-fidelity, 50-trial BO search where each trial takes 4 hours costs 200 hours. With BOHB, most configurations die after few minutes, and only top candidates get full 4-hour treatment. Total cost may drop to 20–30 hours for same quality result.

My favorite part of multi-fidelity BO: it matches how humans tune models. Train for few epochs, glance at loss curve, mutter “that’s terrible,” kill it. BOHB automates that instinct with principled framework underneath.

## Recall
1. What two pieces define a Gaussian Process?
2. Why is Matérn-5/2 a better default than RBF?
3. Why does GP prediction cost O(n³), and how do sparse GPs reduce it?
4. Why is GP classification harder than GP regression?
5. How does Expected Improvement balance exploration and exploitation, and what knob does UCB give?
6. How does BOHB cut the cost of hyperparameter tuning?

<details><summary>Answers</summary>

1. A mean function m(x) and a kernel (covariance) function k(x, x′).
2. RBF gives infinitely differentiable functions, which are too smooth for real data and can give overconfident predictions between points. Matérn-5/2 is smooth enough but rough enough to stay realistic.
3. The prediction formula inverts an n×n matrix. Sparse GPs use m inducing points (m much smaller than n), which brings cost down to O(nm²).
4. The likelihood is Bernoulli, not Gaussian, so the posterior is no longer in closed form; you need Laplace approximation, Expectation Propagation, or variational inference.
5. EI averages the improvement over the current best across the GP's posterior, so a point with a lower mean but large uncertainty can still score high. UCB = μ(x) + κσ(x), and κ is an explicit dial: high for exploration, low for exploitation.
6. It uses Hyperband (successive halving on cheap low-fidelity runs) to kill bad configurations early, and a TPE surrogate to propose good configurations; only the top candidates get the full budget.

</details>

## Related on BackpropBytes
- [143 — Prereq: Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [054 — Solving Systems Without Inverting Matrices](../topics/054-solving-systems-without-inverting-matrices.html)
- [131 — When Matrices Get Too Big](../topics/131-when-matrices-get-too-big.html)
- [Linear algebra at scale](../learn/28-linear-algebra-at-scale.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
