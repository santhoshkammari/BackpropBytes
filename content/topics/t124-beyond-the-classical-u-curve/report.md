# 124 — Beyond the classical U-curve

**Part:** 04 Classical Machine Learning › Generalization: Bias–Variance, Regularization & Optimization
**Status:** done
**Slug:** beyond-the-classical-u-curve
**Method:** primary sources (papers) → cross-check → notes → report

## The short version

The textbook U-curve says test error falls, bottoms out, then rises as the model gets more
complex. The modern curve has a second descent after the rise: test error peaks exactly where
the model becomes able to fit the training data perfectly, then improves again as the model
grows further. That is **double descent**. It was seen in the 1980s and 1990s, named in 2019,
and it is now the default mental model for why overparameterized networks work.

The one-line lesson: **capacity is not the thing that hurts. Being just barely able to
interpolate is.**

<figure class="dg">
<svg viewBox="0 0 480 470" role="img" aria-label="Two curves. Classical U-curve: bias squared falls, variance rises, total error is a U with one minimum. Double descent: the same U on the left, then a sharp peak at the interpolation threshold, then the error falls again below the classical minimum.">
<defs><marker id="p124a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Classical U-curve</text>
<text class="s m" x="20" y="44">one minimum, then worse forever</text>
<path class="gr" d="M60,182 H340 M60,142 H340 M60,102 H340"/>
<path class="ln" d="M60,62 V182 H350"/>
<text class="s m" x="185" y="224" text-anchor="middle">capacity →</text>
<path class="la" d="M60.0,74.0 L66.9,82.5 L73.8,90.3 L80.8,97.6 L87.7,104.2 L94.6,110.3 L101.5,116.0 L108.5,121.2 L115.4,126.0 L122.3,130.4 L129.2,134.5 L136.2,138.2 L143.1,141.7 L150.0,144.8 L156.9,147.8 L163.8,150.5 L170.8,152.9 L177.7,155.2 L184.6,157.3 L191.5,159.3 L198.5,161.1 L205.4,162.7 L212.3,164.2 L219.2,165.6 L226.2,166.9 L233.1,168.1 L240.0,169.2 L246.9,170.2 L253.8,171.1 L260.8,172.0 L267.7,172.8 L274.6,173.5 L281.5,174.2 L288.5,174.8 L295.4,175.4 L302.3,175.9 L309.2,176.4 L316.2,176.8 L323.1,177.2 L330.0,177.6"/>
<path class="lw" d="M60.0,178.4 L66.9,178.1 L73.8,177.8 L80.8,177.5 L87.7,177.1 L94.6,176.7 L101.5,176.3 L108.5,175.8 L115.4,175.3 L122.3,174.8 L129.2,174.2 L136.2,173.6 L143.1,172.9 L150.0,172.2 L156.9,171.4 L163.8,170.6 L170.8,169.7 L177.7,168.7 L184.6,167.6 L191.5,166.5 L198.5,165.2 L205.4,163.9 L212.3,162.4 L219.2,160.9 L226.2,159.2 L233.1,157.4 L240.0,155.4 L246.9,153.3 L253.8,151.0 L260.8,148.5 L267.7,145.8 L274.6,142.9 L281.5,139.8 L288.5,136.4 L295.4,132.8 L302.3,128.8 L309.2,124.6 L316.2,120.0 L323.1,115.0 L330.0,109.7"/>
<path class="lo" d="M60.0,65.6 L66.9,73.8 L73.8,81.3 L80.8,88.2 L87.7,94.5 L94.6,100.3 L101.5,105.5 L108.5,110.2 L115.4,114.5 L122.3,118.4 L129.2,121.9 L136.2,125.0 L143.1,127.8 L150.0,130.2 L156.9,132.4 L163.8,134.2 L170.8,135.8 L177.7,137.1 L184.6,138.2 L191.5,139.0 L198.5,139.5 L205.4,139.8 L212.3,139.9 L219.2,139.7 L226.2,139.3 L233.1,138.7 L240.0,137.8 L246.9,136.7 L253.8,135.3 L260.8,133.7 L267.7,131.8 L274.6,129.6 L281.5,127.2 L288.5,124.4 L295.4,121.3 L302.3,117.9 L309.2,114.2 L316.2,110.0 L323.1,105.5 L330.0,100.5"/>
<path class="la" d="M60,206 H82"/><text class="s ac" x="88" y="210">bias²</text>
<path class="lw" d="M160,206 H182"/><text class="s wa" x="188" y="210">variance</text>
<path class="lo" d="M270,206 H292"/><text class="s ok" x="298" y="210">total</text>
<circle class="fo" cx="212.3" cy="139.9" r="4"/>
<text class="h" x="20" y="260">Double descent</text>
<text class="s m" x="20" y="282">the same curve, plus the interpolating regime</text>
<path class="gr" d="M60,420 H340 M60,380 H340 M60,340 H340"/>
<path class="ln" d="M60,300 V420 H350"/>
<text class="s m" x="185" y="458" text-anchor="middle">capacity →</text>
<path class="lo" d="M60.0,348.8 L60.6,349.5 L61.1,350.2 L61.7,350.9 L62.3,351.7 L62.8,352.4 L63.3,353.1 L63.9,353.8 L64.4,354.6 L64.9,355.3 L65.5,356.1 L66.0,356.8 L66.6,357.5 L67.1,358.2 L67.7,359.0 L68.2,359.7 L68.8,360.4 L69.4,361.1 L70.0,361.8 L70.6,362.6 L71.3,363.3 L71.9,364.0 L72.6,364.6 L73.3,365.3 L74.0,366.0 L74.7,366.7 L75.5,367.3 L76.3,368.0 L77.1,368.7 L77.9,369.4 L78.8,370.0 L79.6,370.7 L80.5,371.4 L81.4,372.1 L82.3,372.7 L83.2,373.4 L84.1,374.0 L85.0,374.7 L85.9,375.3 L86.8,375.9 L87.7,376.5 L88.7,377.1 L89.6,377.7 L90.5,378.3 L91.4,378.9 L92.3,379.4 L93.2,380.0 L94.1,380.5 L95.0,381.0 L95.9,381.5 L96.8,382.0 L97.6,382.4 L98.5,382.9 L99.4,383.3 L100.2,383.8 L101.1,384.2 L102.0,384.6 L102.9,385.0 L103.8,385.4 L104.6,385.7 L105.5,386.1 L106.4,386.5 L107.2,386.8 L108.1,387.2 L109.0,387.5 L109.9,387.8 L110.8,388.2 L111.6,388.5 L112.5,388.8 L113.4,389.1 L114.2,389.4 L115.1,389.7 L116.0,390.0 L116.9,390.3 L117.8,390.6 L118.6,390.9 L119.5,391.1 L120.4,391.4 L121.2,391.6 L122.1,391.9 L123.0,392.1 L123.9,392.4 L124.8,392.6 L125.6,392.8 L126.5,393.0 L127.4,393.3 L128.2,393.5 L129.1,393.7 L130.0,393.9 L130.9,394.1 L131.8,394.2 L132.6,394.4 L133.5,394.6 L134.4,394.8 L135.3,394.9 L136.1,395.1 L137.0,395.2 L137.9,395.4 L138.8,395.6 L139.7,395.7 L140.5,395.9 L141.4,396.0 L142.3,396.1 L143.3,396.3 L144.2,396.4 L145.1,396.5 L146.0,396.7 L146.9,396.8 L147.8,396.9 L148.7,397.0 L149.5,397.1 L150.4,397.2 L151.3,397.2 L152.2,397.3 L153.0,397.4 L153.9,397.4 L154.7,397.5 L155.6,397.5 L156.4,397.5 L157.2,397.5 L158.0,397.5 L158.8,397.5 L159.6,397.4 L160.3,397.4 L161.1,397.4 L161.9,397.3 L162.6,397.2 L163.4,397.1 L164.1,397.1 L164.9,397.0 L165.6,396.9 L166.3,396.7 L167.0,396.6 L167.7,396.5 L168.4,396.3 L169.1,396.2 L169.8,396.0 L170.4,395.9 L171.1,395.7 L171.7,395.5 L172.4,395.3 L173.0,395.1 L173.6,394.9 L174.2,394.7 L174.8,394.5 L175.4,394.3 L175.9,394.1 L176.5,393.8 L177.0,393.6 L177.6,393.3 L178.1,393.1 L178.6,392.8 L179.1,392.6 L179.6,392.3 L180.1,392.0 L180.5,391.7 L181.0,391.4 L181.5,391.1 L181.9,390.8 L182.4,390.4 L182.8,390.1 L183.2,389.8 L183.6,389.4 L184.0,389.0 L184.4,388.6 L184.8,388.3 L185.2,387.8 L185.6,387.4 L186.0,387.0 L186.4,386.6 L186.7,386.1 L187.1,385.7 L187.4,385.3 L187.8,384.8 L188.1,384.4 L188.4,384.0 L188.7,383.5 L189.0,383.0 L189.3,382.6 L189.6,382.1 L189.9,381.6 L190.2,381.0 L190.4,380.5 L190.7,379.9 L191.0,379.3 L191.2,378.7 L191.5,378.1 L191.8,377.4 L192.0,376.7 L192.3,375.9 L192.5,375.2 L192.8,374.4 L193.0,373.5 L193.2,372.6 L193.5,371.7 L193.7,370.7 L194.0,369.7 L194.2,368.6 L194.4,367.6 L194.7,366.4 L194.9,365.3 L195.1,364.1 L195.3,363.0 L195.5,361.7 L195.8,360.5 L196.0,359.3 L196.2,358.0 L196.4,356.7 L196.6,355.4 L196.7,354.1 L196.9,352.8 L197.1,351.5 L197.3,350.2 L197.4,348.9 L197.6,347.6 L197.8,346.3 L197.9,345.0 L198.0,343.6 L198.2,342.2 L198.3,340.6 L198.4,338.9 L198.5,337.2 L198.6,335.3 L198.7,333.5 L198.8,331.6 L198.9,329.8 L199.0,327.9 L199.1,326.0 L199.1,324.2 L199.2,322.5 L199.3,320.8 L199.3,319.2 L199.4,317.7 L199.5,316.3 L199.5,315.1 L199.6,314.0 L199.7,313.0 L199.8,312.3 L199.8,311.7 L199.9,311.4 L200.0,311.2 L200.1,311.4 L200.2,311.7 L200.2,312.3 L200.3,313.0 L200.4,314.0 L200.5,315.1 L200.5,316.4 L200.6,317.8 L200.7,319.3 L200.7,320.9 L200.8,322.6 L200.9,324.3 L200.9,326.1 L201.0,328.0 L201.1,329.9 L201.2,331.8 L201.3,333.6 L201.4,335.5 L201.5,337.2 L201.6,339.0 L201.7,340.6 L201.8,342.2 L202.0,343.7 L202.1,345.0 L202.2,346.3 L202.4,347.5 L202.5,348.8 L202.7,350.0 L202.9,351.3 L203.0,352.5 L203.2,353.8 L203.3,355.0 L203.5,356.2 L203.7,357.4 L203.9,358.6 L204.1,359.8 L204.3,360.9 L204.5,362.0 L204.7,363.2 L204.9,364.2 L205.1,365.3 L205.4,366.4 L205.6,367.4 L205.9,368.4 L206.1,369.3 L206.4,370.2 L206.7,371.1 L207.0,372.0 L207.3,372.8 L207.6,373.6 L208.0,374.4 L208.3,375.1 L208.6,375.8 L209.0,376.4 L209.4,377.1 L209.7,377.7 L210.1,378.3 L210.5,378.8 L210.9,379.4 L211.3,379.9 L211.7,380.4 L212.2,380.9 L212.6,381.4 L213.0,381.9 L213.5,382.4 L213.9,382.8 L214.4,383.3 L214.9,383.7 L215.3,384.2 L215.8,384.6 L216.3,385.0 L216.8,385.5 L217.3,385.9 L217.8,386.4 L218.3,386.8 L218.8,387.2 L219.4,387.6 L219.9,388.0 L220.4,388.4 L221.0,388.7 L221.6,389.1 L222.1,389.4 L222.7,389.8 L223.3,390.1 L223.9,390.4 L224.5,390.7 L225.1,391.1 L225.7,391.4 L226.3,391.7 L226.9,392.0 L227.5,392.3 L228.2,392.6 L228.8,392.9 L229.5,393.2 L230.1,393.5 L230.8,393.8 L231.5,394.0 L232.2,394.3 L232.9,394.6 L233.6,394.9 L234.3,395.2 L235.0,395.4 L235.7,395.7 L236.5,396.0 L237.2,396.2 L237.9,396.5 L238.7,396.7 L239.5,397.0 L240.2,397.2 L241.0,397.5 L241.8,397.7 L242.6,397.9 L243.4,398.2 L244.2,398.4 L245.0,398.6 L245.8,398.9 L246.6,399.1 L247.4,399.3 L248.2,399.5 L249.0,399.8 L249.8,400.0 L250.6,400.2 L251.4,400.4 L252.3,400.6 L253.1,400.8 L253.9,401.0 L254.7,401.2 L255.5,401.4 L256.4,401.6 L257.2,401.8 L258.0,402.0 L258.9,402.1 L259.7,402.3 L260.6,402.5 L261.5,402.7 L262.4,402.9 L263.3,403.0 L264.2,403.2 L265.1,403.4 L266.1,403.6 L267.0,403.7 L268.0,403.9 L269.0,404.1 L270.0,404.2 L271.0,404.4 L272.1,404.6 L273.2,404.8 L274.3,404.9 L275.4,405.1 L276.5,405.3 L277.7,405.4 L278.8,405.6 L280.0,405.8 L281.2,405.9 L282.4,406.1 L283.6,406.3 L284.8,406.4 L286.0,406.6 L287.2,406.7 L288.4,406.9 L289.6,407.0 L290.8,407.2 L292.0,407.3 L293.3,407.5 L294.5,407.6 L295.6,407.7 L296.8,407.9 L298.0,408.0 L299.2,408.1 L300.3,408.2 L301.5,408.4 L302.7,408.5 L303.8,408.6 L305.0,408.7 L306.2,408.8 L307.3,408.9 L308.5,409.0 L309.7,409.0 L310.8,409.1 L312.0,409.2 L313.2,409.3 L314.3,409.4 L315.5,409.5 L316.7,409.6 L317.8,409.6 L319.0,409.7 L320.2,409.8 L321.3,409.9 L322.5,410.0 L323.7,410.1 L324.8,410.2 L326.0,410.2"/>
<path class="lw dash" d="M200,300 V420"/>
<text class="s wa" x="196" y="316" text-anchor="end">interpolation threshold</text>
<text class="s m" x="122" y="440" text-anchor="middle">under-parameterized</text>
<text class="s m" x="282" y="440" text-anchor="middle">over-parameterized</text>
<circle class="fo" cx="158.0" cy="397.5" r="4"/>
<circle class="fo" cx="326.0" cy="410.2" r="4"/>
<text class="s ok" x="300" y="372" text-anchor="middle">second minimum is lower</text>
</svg>
<figcaption>Left: bias squared falls and variance rises, so the classical curve has one minimum. Right: past the interpolation threshold the error falls again, below that minimum.</figcaption>
</figure>

## 1. Double descent: when the classical story breaks

The classical argument is the bias–variance decomposition. For squared loss, for a fixed
estimator `f̂` trained on a random dataset,

```
E[(y − f̂(x))²] = σ²  +  bias²(f̂)  +  variance(f̂)
                  floor   too simple    too sensitive
```

As capacity grows, bias² usually falls and variance usually rises. Their sum is a U with a
single minimum: the sweet spot. This is the picture in Geman, Bienenstock and Doursat's
"Neural networks and the bias/variance dilemma" (Neural Computation, 1992), and every ML
course since.

The decomposition is an identity, and it stays true. What breaks is the assumption that
variance must keep rising with capacity. Around the point where the model can fit the
training set exactly, something else starts happening: among all the fits that achieve zero
training error, the optimizer picks one with a *small* norm, and the variance of that pick
falls as the model gets bigger.

The double-descent curve has three regions:

| region | capacity vs samples | train error | test error | what dominates |
|---|---|---|---|---|
| underparameterized | p < n | > 0 | falls, then rises | bias falls, variance rises |
| interpolation threshold | p ≈ n | ≈ 0 | **peak** | one fit, huge norm, variance |
| overparameterized | p > n | 0 | falls again | min-norm shrinks, variance falls |

Belkin, Hsu, Ma and Mandal gave the curve its name and its evidence in "Reconciling modern
machine learning practice and the bias-variance trade-off" (PNAS 2019; arXiv:1812.11118).
Their experiments used random Fourier features on MNIST, decision trees, and small neural
networks. In the MNIST experiment the test risk follows the classical U up to the
interpolation threshold, spikes there, and then falls *below* the best classical value as
the number of features grows. The model with the fewest features that can interpolate is the
worst one; the kernel machine (features → ∞) is the best of the family.

It is not a new curve, only a newly famous one. Vallet, Cailton and Refregier drew the
pseudo-inverse learning curve in 1989; Opper and coauthors analysed learning curves against
the ratio of samples to parameters in the 1990s; Advani & Saxe (2017) and Spigler et al.
(2018) found the same peak in physics-style analyses of neural networks, calling it a
*jamming transition*. Loog et al. collected this prehistory in "A brief prehistory of double
descent" (PNAS 2020; arXiv:2004.04328).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three small plots side by side: test error against model size, against training epochs and against number of samples. Each shows a first descent, a peak and a second descent. The peak moves with the interpolation threshold.">
<text class="h" x="20" y="22">Three axes, one shape</text><text class="s h" x="94" y="52" text-anchor="middle">model size</text><path class="ln" d="M30,196 H158 M30,196 V90"/><path class="lo" d="M30.0,139.5 L30.6,140.3 L31.2,141.1 L31.8,142.0 L32.5,142.8 L33.1,143.7 L33.7,144.6 L34.3,145.5 L34.9,146.3 L35.5,147.2 L36.2,148.1 L36.8,148.9 L37.4,149.8 L38.0,150.7 L38.6,151.5 L39.2,152.4 L39.8,153.2 L40.5,154.0 L41.1,154.8 L41.7,155.6 L42.3,156.4 L42.9,157.1 L43.5,157.9 L44.2,158.6 L44.8,159.3 L45.4,159.9 L46.0,160.6 L46.6,161.2 L47.2,161.9 L47.8,162.5 L48.5,163.1 L49.1,163.7 L49.7,164.3 L50.3,164.9 L50.9,165.4 L51.5,166.0 L52.2,166.5 L52.8,167.1 L53.4,167.6 L54.0,168.1 L54.6,168.6 L55.2,169.0 L55.8,169.5 L56.5,170.0 L57.1,170.4 L57.7,170.8 L58.3,171.2 L58.9,171.6 L59.5,172.0 L60.2,172.3 L60.8,172.7 L61.4,173.0 L62.0,173.3 L62.6,173.6 L63.2,173.9 L63.8,174.2 L64.5,174.5 L65.1,174.7 L65.7,174.9 L66.3,175.2 L66.9,175.4 L67.5,175.6 L68.2,175.8 L68.8,175.9 L69.4,176.1 L70.0,176.2 L70.6,176.4 L71.2,176.5 L71.8,176.6 L72.5,176.7 L73.1,176.8 L73.7,176.9 L74.3,176.9 L74.9,177.0 L75.5,177.0 L76.2,177.0 L76.8,177.1 L77.4,177.1 L78.1,177.1 L78.7,177.1 L79.3,177.0 L80.0,177.0 L80.6,176.9 L81.2,176.9 L81.9,176.8 L82.5,176.7 L83.1,176.6 L83.8,176.5 L84.4,176.3 L85.0,176.2 L85.6,176.0 L86.2,175.9 L86.8,175.7 L87.4,175.5 L87.9,175.3 L88.5,175.0 L89.1,174.8 L89.6,174.5 L90.2,174.3 L90.7,174.0 L91.2,173.8 L91.8,173.5 L92.3,173.2 L92.8,172.9 L93.3,172.6 L93.8,172.3 L94.3,171.9 L94.8,171.6 L95.3,171.2 L95.8,170.8 L96.3,170.4 L96.7,170.0 L97.2,169.5 L97.7,169.1 L98.1,168.6 L98.6,168.0 L99.1,167.5 L99.5,166.9 L100.0,166.3 L100.4,165.6 L100.9,164.9 L101.3,164.2 L101.8,163.4 L102.2,162.7 L102.7,161.9 L103.1,161.0 L103.6,160.2 L104.0,159.3 L104.5,158.4 L104.9,157.5 L105.3,156.5 L105.8,155.6 L106.2,154.6 L106.6,153.6 L107.0,152.5 L107.4,151.4 L107.8,150.4 L108.2,149.2 L108.6,148.1 L109.0,147.0 L109.3,145.8 L109.7,144.6 L110.1,143.4 L110.4,142.1 L110.7,140.9 L111.1,139.5 L111.4,138.0 L111.7,136.4 L112.0,134.6 L112.2,132.7 L112.5,130.8 L112.8,128.8 L113.0,126.7 L113.3,124.6 L113.5,122.5 L113.8,120.5 L114.0,118.4 L114.2,116.5 L114.5,114.6 L114.7,112.8 L114.9,111.1 L115.1,109.5 L115.3,108.2 L115.5,106.9 L115.8,105.9 L116.0,105.1 L116.2,104.5 L116.4,104.2 L116.6,104.1 L116.9,104.4 L117.1,104.9 L117.3,105.6 L117.5,106.6 L117.7,107.8 L117.9,109.2 L118.1,110.8 L118.3,112.6 L118.5,114.4 L118.7,116.4 L118.9,118.5 L119.0,120.7 L119.2,122.9 L119.4,125.1 L119.6,127.4 L119.8,129.6 L120.0,131.9 L120.2,134.0 L120.4,136.2 L120.6,138.2 L120.9,140.1 L121.1,142.0 L121.3,143.6 L121.6,145.1 L121.8,146.5 L122.0,147.9 L122.3,149.3 L122.5,150.6 L122.7,151.9 L123.0,153.2 L123.2,154.5 L123.4,155.7 L123.7,157.0 L123.9,158.2 L124.1,159.3 L124.4,160.5 L124.7,161.6 L124.9,162.7 L125.2,163.8 L125.5,164.8 L125.8,165.8 L126.1,166.8 L126.5,167.7 L126.8,168.6 L127.2,169.5 L127.6,170.4 L128.0,171.2 L128.5,172.0 L128.9,172.7 L129.4,173.4 L129.9,174.1 L130.5,174.7 L131.0,175.2 L131.6,175.8 L132.2,176.3 L132.8,176.7 L133.4,177.2 L134.1,177.6 L134.7,178.0 L135.4,178.3 L136.0,178.7 L136.7,179.0 L137.3,179.3 L138.0,179.6 L138.7,179.9 L139.4,180.2 L140.0,180.5 L140.7,180.7 L141.3,181.0 L142.0,181.3 L142.6,181.6 L143.2,181.9 L143.8,182.2 L144.5,182.4 L145.1,182.7 L145.7,182.9 L146.3,183.1 L146.9,183.3 L147.5,183.5 L148.2,183.7 L148.8,183.9 L149.4,184.0 L150.0,184.2 L150.6,184.3 L151.2,184.5 L151.8,184.6 L152.5,184.8 L153.1,184.9 L153.7,185.0 L154.3,185.2 L154.9,185.3 L155.5,185.5 L156.2,185.6 L156.8,185.8 L157.4,185.9 L158.0,186.1"/><text class="s m" x="94" y="214" text-anchor="middle">bigger model →</text><text class="s h" x="246" y="52" text-anchor="middle">epochs</text><path class="ln" d="M182,196 H310 M182,196 V90"/><path class="lo" d="M182.0,130.3 L182.5,131.3 L183.1,132.3 L183.6,133.3 L184.1,134.3 L184.6,135.3 L185.2,136.4 L185.7,137.4 L186.2,138.4 L186.8,139.5 L187.3,140.5 L187.8,141.6 L188.3,142.6 L188.9,143.6 L189.4,144.6 L189.9,145.6 L190.5,146.6 L191.0,147.6 L191.5,148.5 L192.1,149.4 L192.6,150.3 L193.1,151.2 L193.7,152.0 L194.2,152.8 L194.8,153.6 L195.4,154.3 L195.9,155.1 L196.5,155.8 L197.0,156.5 L197.6,157.3 L198.2,157.9 L198.8,158.6 L199.3,159.3 L199.9,159.9 L200.5,160.6 L201.1,161.2 L201.7,161.7 L202.3,162.3 L202.8,162.8 L203.4,163.3 L204.0,163.8 L204.6,164.2 L205.2,164.7 L205.8,165.0 L206.3,165.4 L206.9,165.7 L207.5,165.9 L208.1,166.1 L208.7,166.3 L209.2,166.5 L209.8,166.6 L210.4,166.6 L211.0,166.6 L211.6,166.6 L212.2,166.6 L212.7,166.5 L213.3,166.4 L213.9,166.3 L214.5,166.1 L215.1,165.9 L215.7,165.7 L216.2,165.4 L216.8,165.1 L217.4,164.8 L218.0,164.5 L218.6,164.1 L219.1,163.7 L219.7,163.3 L220.3,162.9 L220.9,162.5 L221.4,162.0 L222.0,161.5 L222.5,161.0 L223.1,160.5 L223.6,160.0 L224.2,159.4 L224.8,158.8 L225.3,158.3 L225.9,157.6 L226.4,157.0 L227.0,156.3 L227.5,155.7 L228.1,155.0 L228.6,154.2 L229.1,153.5 L229.7,152.7 L230.2,151.9 L230.7,151.0 L231.3,150.1 L231.8,149.2 L232.3,148.3 L232.8,147.3 L233.3,146.3 L233.8,145.3 L234.3,144.2 L234.8,143.1 L235.3,141.9 L235.8,140.7 L236.3,139.2 L236.8,137.7 L237.3,136.0 L237.8,134.1 L238.2,132.2 L238.7,130.2 L239.2,128.2 L239.7,126.1 L240.1,124.1 L240.6,122.0 L241.1,119.9 L241.5,118.0 L242.0,116.0 L242.4,114.2 L242.8,112.5 L243.3,110.9 L243.7,109.4 L244.1,108.1 L244.5,107.0 L244.9,106.1 L245.3,105.4 L245.6,105.0 L246.0,104.8 L246.3,105.0 L246.7,105.3 L247.0,105.9 L247.3,106.8 L247.6,107.8 L247.8,109.0 L248.1,110.4 L248.4,111.9 L248.6,113.6 L248.9,115.4 L249.1,117.2 L249.3,119.1 L249.6,121.1 L249.8,123.1 L250.0,125.2 L250.3,127.2 L250.5,129.2 L250.8,131.1 L251.0,133.0 L251.3,134.8 L251.5,136.5 L251.8,138.1 L252.1,139.6 L252.4,140.9 L252.7,142.1 L253.0,143.3 L253.3,144.4 L253.7,145.5 L254.0,146.6 L254.3,147.7 L254.6,148.7 L255.0,149.7 L255.3,150.7 L255.6,151.7 L256.0,152.6 L256.3,153.5 L256.7,154.4 L257.0,155.3 L257.4,156.2 L257.8,157.0 L258.1,157.8 L258.5,158.6 L258.9,159.4 L259.3,160.2 L259.7,161.0 L260.1,161.7 L260.5,162.4 L260.9,163.1 L261.4,163.8 L261.8,164.5 L262.2,165.1 L262.7,165.8 L263.1,166.4 L263.5,166.9 L264.0,167.5 L264.4,168.0 L264.9,168.6 L265.4,169.1 L265.9,169.6 L266.3,170.0 L266.8,170.5 L267.3,170.9 L267.8,171.4 L268.3,171.8 L268.8,172.2 L269.4,172.6 L269.9,173.0 L270.4,173.3 L271.0,173.7 L271.5,174.1 L272.1,174.4 L272.7,174.8 L273.2,175.1 L273.8,175.5 L274.4,175.8 L275.0,176.1 L275.6,176.4 L276.2,176.6 L276.9,176.9 L277.5,177.2 L278.1,177.4 L278.8,177.6 L279.4,177.8 L280.1,178.0 L280.7,178.2 L281.4,178.4 L282.1,178.6 L282.8,178.8 L283.5,179.0 L284.2,179.1 L284.9,179.3 L285.6,179.5 L286.4,179.6 L287.1,179.8 L287.9,179.9 L288.7,180.1 L289.5,180.2 L290.3,180.4 L291.1,180.5 L291.9,180.6 L292.8,180.7 L293.6,180.9 L294.5,181.0 L295.4,181.0 L296.3,181.1 L297.2,181.2 L298.1,181.3 L299.0,181.4 L299.9,181.4 L300.8,181.5 L301.8,181.6 L302.7,181.6 L303.6,181.7 L304.5,181.8 L305.5,181.8 L306.4,181.9 L307.3,182.0 L308.2,182.1 L309.1,182.1 L310.0,182.2"/><text class="s m" x="246" y="214" text-anchor="middle">train longer →</text><text class="s h" x="398" y="52" text-anchor="middle">samples</text><path class="ln" d="M334,196 H462 M334,196 V90"/><path class="lo" d="M334.0,153.6 L334.7,153.9 L335.3,154.3 L336.0,154.6 L336.7,155.0 L337.3,155.4 L338.0,155.8 L338.7,156.2 L339.3,156.6 L340.0,157.0 L340.7,157.4 L341.3,157.8 L342.0,158.2 L342.7,158.6 L343.3,158.9 L344.0,159.3 L344.7,159.6 L345.3,159.9 L346.0,160.2 L346.7,160.5 L347.3,160.7 L348.0,160.9 L348.7,161.1 L349.3,161.2 L350.0,161.3 L350.7,161.4 L351.3,161.4 L352.0,161.5 L352.7,161.5 L353.3,161.5 L354.0,161.5 L354.7,161.5 L355.3,161.5 L356.0,161.4 L356.7,161.3 L357.3,161.2 L358.0,161.1 L358.7,160.9 L359.3,160.7 L360.0,160.5 L360.7,160.3 L361.3,160.1 L362.0,159.8 L362.7,159.5 L363.3,159.1 L364.0,158.8 L364.7,158.4 L365.3,157.9 L366.0,157.5 L366.7,157.0 L367.3,156.4 L368.0,155.9 L368.7,155.3 L369.4,154.7 L370.1,154.0 L370.8,153.4 L371.5,152.7 L372.2,151.9 L372.9,151.2 L373.6,150.4 L374.3,149.6 L375.0,148.8 L375.6,147.9 L376.3,147.1 L377.0,146.2 L377.6,145.3 L378.3,144.3 L378.9,143.3 L379.6,142.4 L380.2,141.3 L380.8,140.3 L381.4,139.3 L382.0,138.2 L382.6,137.0 L383.1,135.8 L383.7,134.4 L384.2,132.9 L384.8,131.3 L385.3,129.7 L385.8,128.0 L386.3,126.3 L386.9,124.5 L387.4,122.8 L387.8,121.0 L388.3,119.3 L388.8,117.6 L389.3,115.9 L389.8,114.3 L390.2,112.8 L390.7,111.4 L391.1,110.1 L391.6,109.0 L392.0,107.9 L392.4,107.0 L392.9,106.3 L393.3,105.8 L393.7,105.4 L394.1,105.3 L394.5,105.3 L394.9,105.4 L395.3,105.7 L395.7,106.1 L396.0,106.7 L396.4,107.3 L396.7,108.1 L397.1,108.9 L397.4,109.8 L397.7,110.8 L398.1,111.9 L398.4,113.1 L398.7,114.2 L399.1,115.4 L399.4,116.7 L399.7,118.0 L400.1,119.2 L400.4,120.5 L400.8,121.8 L401.1,123.0 L401.5,124.3 L401.9,125.5 L402.3,126.6 L402.7,127.8 L403.1,129.0 L403.5,130.3 L403.9,131.6 L404.3,133.0 L404.7,134.4 L405.1,135.9 L405.5,137.4 L405.9,138.9 L406.3,140.4 L406.8,142.0 L407.2,143.5 L407.6,145.0 L408.1,146.5 L408.5,148.0 L409.0,149.5 L409.4,150.9 L409.9,152.3 L410.4,153.6 L410.9,154.9 L411.4,156.1 L411.9,157.3 L412.4,158.4 L412.9,159.4 L413.5,160.3 L414.0,161.2 L414.6,162.1 L415.2,162.9 L415.8,163.6 L416.4,164.3 L417.0,165.0 L417.7,165.7 L418.3,166.3 L419.0,166.9 L419.6,167.4 L420.3,167.9 L420.9,168.4 L421.6,168.9 L422.2,169.4 L422.9,169.8 L423.5,170.2 L424.2,170.6 L424.8,171.0 L425.5,171.4 L426.1,171.8 L426.7,172.1 L427.3,172.5 L427.9,172.9 L428.4,173.2 L429.0,173.5 L429.5,173.8 L430.0,174.1 L430.5,174.3 L431.0,174.6 L431.5,174.8 L432.0,174.9 L432.4,175.1 L432.9,175.3 L433.4,175.4 L433.9,175.5 L434.3,175.6 L434.8,175.7 L435.3,175.8 L435.8,175.9 L436.4,176.0 L436.9,176.1 L437.5,176.2 L438.1,176.3 L438.7,176.4 L439.3,176.5 L440.0,176.6 L440.7,176.7 L441.4,176.8 L442.1,177.0 L442.9,177.1 L443.7,177.2 L444.6,177.3 L445.4,177.3 L446.3,177.4 L447.1,177.5 L448.0,177.6 L449.0,177.7 L449.9,177.7 L450.8,177.8 L451.7,177.9 L452.7,177.9 L453.6,178.0 L454.6,178.1 L455.5,178.2 L456.5,178.2 L457.4,178.3 L458.3,178.4 L459.3,178.4 L460.2,178.5 L461.1,178.6 L462.0,178.7"/><text class="s m" x="398" y="214" text-anchor="middle">more data →</text><text class="s m" x="20" y="240">The peak follows the interpolation threshold, wherever it sits.</text>
</svg>
<figcaption>Model size, training epochs and number of samples trace the same shape, because each moves the effective model complexity.</figcaption>
</figure>

Three axes carry the same shape (Nakkiran et al., "Deep Double Descent", arXiv:1912.02292):

- **Model-wise**: fix the data, grow the model (width, features, parameters).
- **Epoch-wise**: fix the model, train longer. Train error hits zero in the middle, test
  error rises then falls again. "Training longer can correct overfitting."
- **Sample-wise**: fix the model, add samples. Near the threshold, more data can *hurt*,
  because it moves the interpolation point to the right, into the model you already have.

## 2. The experiment that changed everything

Two experiments, five years apart, made the U-curve untenable.

**Random labels (Zhang, Bengio, Hardt, Recht, Vinyals, ICLR 2017,
"Understanding deep learning requires rethinking generalization", arXiv:1611.03530).**
Take CIFAR-10 or ImageNet and replace every label with a random one. Train a standard
Inception, AlexNet or MLP. Result: **training error reaches 0**, while test error is at
chance. The same happens if the pixels are shuffled, or replaced by Gaussian noise. Explicit
regularization (dropout, weight decay, data augmentation) does not prevent the fit. Training
takes only a small constant factor longer than on real labels. They also prove that a
two-layer ReLU network with `2n + d` parameters can shatter `n` points.

This is a controlled bomb under classical learning theory. The model, the hypothesis class,
the optimizer and the hyperparameters are unchanged; only the labels change. Yet the
generalization gap goes from small to the maximum possible. Any bound that depends only on
the hypothesis class (VC dimension, Rademacher complexity, uniform stability) predicts the
same value in both cases, so it cannot explain the good case. Capacity is huge in both;
generalization is good in only one. Something about the data and the algorithm must be doing
the work.

**The curve in a controlled model (Belkin et al. 2019).** Random Fourier features on MNIST
are a model family where the number of parameters is a dial. Test risk traces the double
descent curve, and the coefficient norm peaks at the interpolation threshold and then falls.
The mechanism becomes visible: at `p ≈ n` the features are forced to fit every training
point, noise included, and the unique solution has a huge norm. For `p > n` there are many
interpolating solutions, and the minimum-norm one is smoother and smaller.

**The deep version (Nakkiran et al. 2019).** The same curve shows up for ResNets, plain CNNs
and Transformers on CIFAR-10, CIFAR-100 and IWSLT'14, with SGD or Adam, with and without data
augmentation. Label noise sharpens the peak; clean data often shows a plateau instead. In
one language-translation setting, quadrupling the training samples made test performance
worse. Ensembling helps most exactly in the critical region, which supports the
"one fragile interpolant" explanation.

## 3. The interpolation threshold

The threshold is the capacity at which the model first fits the training set exactly. In a
linear model with `n` samples and `p` features it is `p ≈ n`. More generally Nakkiran
defines the **effective model complexity (EMC)** of a training procedure as the largest
number of samples on which it can reach near-zero training error (they use ε = 0.1), and the
peak sits at `EMC ≈ n`.

Why is the error worst there?

- At `p = n` the system `Xw = y` is square. There is exactly one solution (generically), and
  it must satisfy every noisy equation. The solution is `w = X⁻¹y`, so the noise is
  multiplied by `X⁻¹`, whose norm is large when `X` is ill-conditioned.
- Equivalently, it is the minimum-norm solution but there is no freedom left to be minimal:
  the coefficient norm is maximal at the threshold. Belkin's MNIST plot shows the norm peak
  on the same vertical line as the risk peak.
- In isotropic linear regression the variance of the min-norm estimator is proportional to
  `p/(n − p)` below the threshold and `n/(p − n)` above it. It diverges as `p → n` from
  either side (Hastie, Montanari, Rosset, Tibshirani, "Surprises in high-dimensional
  ridgeless least squares interpolation", arXiv:1903.08560).
- Past the threshold the solution set is an affine space of dimension `p − n`. The
  minimum-norm criterion picks the point closest to the origin in that set, and its norm
  falls as the space grows.

The peak is not fixed. Anything that raises the capacity needed to interpolate shifts it
right: more label noise, data augmentation, more samples, less weight decay. Anything that
lowers it shifts it left. Nakkiran uses this as evidence that the peak tracks the threshold
and not the raw parameter count.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="Three boxes for p below n, p equal to n and p above n. Below n there is one fit with small norm. At p equal to n the single interpolating fit has a huge norm, so test error peaks. Above n there are many interpolating fits and the minimum-norm one has a small norm again.">
<text class="h" x="20" y="22">Three regimes as features p grow past samples n</text>
<rect class="bx" x="18" y="42" width="138" height="96" rx="6"/>
<text class="s h" x="87" y="64" text-anchor="middle">p &lt; n</text>
<text class="s" x="87" y="84" text-anchor="middle">overdetermined</text>
<text class="s" x="87" y="102" text-anchor="middle">one least-squares fit</text>
<text class="s ok" x="87" y="120" text-anchor="middle">small norm</text>
<rect class="bxw" x="171" y="42" width="138" height="96" rx="6"/>
<text class="s h" x="240" y="64" text-anchor="middle">p = n</text>
<text class="s" x="240" y="84" text-anchor="middle">exactly determined</text>
<text class="s" x="240" y="102" text-anchor="middle">one interpolating fit</text>
<text class="s wa" x="240" y="120" text-anchor="middle">norm blows up</text>
<rect class="bxo" x="324" y="42" width="138" height="96" rx="6"/>
<text class="s h" x="393" y="64" text-anchor="middle">p &gt; n</text>
<text class="s" x="393" y="84" text-anchor="middle">underdetermined</text>
<text class="s" x="393" y="102" text-anchor="middle">infinitely many fits</text>
<text class="s ok" x="393" y="120" text-anchor="middle">min-norm picks one</text>
<path class="la dash" d="M240,150 V196"/>
<text class="s wa" x="250" y="166">interpolation threshold</text>
<path class="ln" d="M30,192 H450" marker-end="url(#p124b1)"/>
<defs><marker id="p124b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="24" y="212">more capacity →</text>
<text class="s wa" x="240" y="212" text-anchor="middle">test error peaks here</text>
</svg>
<figcaption>At p = n there is a single fit and it has a huge norm; on either side the fit has a much smaller norm.</figcaption>
</figure>

Two practical corollaries from the same paper:

- **Early stopping** helps most in the critically parameterized regime. If early stopping
  prevents the model from ever reaching zero train error, there is no double descent to
  avoid. If the model is large enough, training past the peak is what recovers the low error.
- **Ensembling** helps most at the peak, because the individual interpolants there disagree
  the most.

## 4. Classical theory limitations

What exactly fails?

1. **Class-only bounds cannot see the algorithm.** VC dimension, Rademacher complexity and
   uniform stability are properties of the hypothesis class (and loss), not of which member
   SGD visits. Zhang's random-label experiment holds the class fixed and changes only the
   labels, yet generalization changes completely. The bounds cannot distinguish the two
   cases.
2. **The bounds grow with the data.** Nagarajan and Kolter ("Uniform convergence may be
   unable to explain generalization in deep learning", NeurIPS 2019; arXiv:1902.04742)
   construct overparameterized linear classifiers and networks where two-sided uniform
   convergence bounds are vacuous even for the low-error classifiers found by gradient
   descent, and where the bounds *increase* with the number of samples. A bound that gets
   worse with more data is not tracking generalization.
3. **Empirical capacity measures are unstable.** Jiang et al. ("Fantastic generalization
   measures and where to find them", ICLR 2020; arXiv:1912.02178) trained over 10,000
   networks and compared more than 40 complexity measures. Many norm-based measures not
   only fail but *negatively* correlate with generalization once the optimizer injects
   stochasticity.
4. **Network size is not the capacity control.** Neyshabur, Tomioka and Srebro ("In search
   of the real inductive bias", arXiv:1412.6614) showed in 2014 that increasing the size of a
   one-hidden-layer network does not behave like increasing capacity, and argued that some
   implicit norm-based control must be at work.

So the classical picture is not wrong, it is *local*: it describes the left of the peak
well. It has no vocabulary for a model that fits everything and still generalizes, because
it assumes the fitted function is determined by minimizing training error alone.

## 5. Benign overfitting

**Benign overfitting** is when a predictor fits the training data perfectly, noise included,
and still has near-optimal test error. The name is from Bartlett, Long, Lugosi and Tsigler
("Benign overfitting in linear regression", PNAS 2020; arXiv:1906.11300).

Their result is a characterization, not a slogan. For minimum-norm least squares, the
excess risk is controlled by two effective ranks of the covariance matrix. The short version:

- Split the spectrum of `XᵀX` at a threshold `κ` into large eigenvalues (real signal
  directions) and small ones.
- Benign overfitting happens when the **effective rank of the small-eigenvalue subspace is
  much larger than `n`**. In that subspace there are many directions, each with little
  variance, so fitting the noise there costs almost nothing in prediction error.
- Overparameterization is *essential*: without many "unimportant" directions there is
  nowhere for the noise to go, and the perfect fit must distort the signal.

<figure class="dg">
<svg viewBox="0 0 480 326" role="img" aria-label="A bar chart of covariance eigenvalues. Three tall bars on the left are the signal directions. Many short bars on the right are low-variance directions. A dashed line kappa marks the split. When the short-bar subspace has effective rank much larger than the number of samples, the interpolating model can fit label noise in those directions without hurting prediction.">
<text class="h" x="20" y="22">Benign overfitting: where the noise hides</text><text class="s m" x="20" y="42">eigenvalues of the data covariance XᵀX, sorted</text><rect class="bxa" x="34" y="136" width="12" height="144"/><rect class="bxa" x="50" y="163" width="12" height="117"/><rect class="bxa" x="66" y="186" width="12" height="94"/><rect class="bx" x="82" y="265" width="12" height="15"/><rect class="bx" x="98" y="264" width="12" height="16"/><rect class="bx" x="114" y="260" width="12" height="20"/><rect class="bx" x="130" y="261" width="12" height="19"/><rect class="bx" x="146" y="265" width="12" height="15"/><rect class="bx" x="162" y="262" width="12" height="18"/><rect class="bx" x="178" y="262" width="12" height="18"/><rect class="bx" x="194" y="264" width="12" height="16"/><rect class="bx" x="210" y="260" width="12" height="20"/><rect class="bx" x="226" y="265" width="12" height="15"/><rect class="bx" x="242" y="263" width="12" height="17"/><rect class="bx" x="258" y="262" width="12" height="18"/><rect class="bx" x="274" y="262" width="12" height="18"/><rect class="bx" x="290" y="261" width="12" height="19"/><rect class="bx" x="306" y="260" width="12" height="20"/><rect class="bx" x="322" y="259" width="12" height="21"/><rect class="bx" x="338" y="264" width="12" height="16"/><rect class="bx" x="354" y="261" width="12" height="19"/><path class="lw dash" d="M28,228 H456"/><text class="s wa" x="452" y="224" text-anchor="end">κ</text><path class="ln" d="M28,280 H456"/><text class="s ac" x="52" y="300" text-anchor="middle">few large</text><text class="s ac" x="52" y="316" text-anchor="middle">signal lives here</text><text class="s m" x="300" y="300" text-anchor="middle">many small: effective rank ≫ n</text><text class="s ok" x="300" y="316" text-anchor="middle">label noise hides here, harmless</text>
</svg>
<figcaption>The signal sits in the few large eigenvalues; the label noise is absorbed by the many small ones.</figcaption>
</figure>

The intuition is a budget. A perfect fit must spend its freedom somewhere. If it spends it in
directions the target does not use, the prediction is unharmed. If the target has weight in
those directions, or if there are too few of them, the same fit becomes harmful. This is why
the same interpolating estimator can be excellent on one covariance and catastrophic on
another; Dar et al. ("A farewell to the bias-variance tradeoff?", arXiv:2109.02355) collect
both sides, including classical examples where min-norm interpolation reconstructs the
signal catastrophically badly.

Hastie et al. add a practical warning. In their high-dimensional asymptotics, min-norm
interpolation can be nearly optimal in some regimes, but near the threshold it is much worse
than optimally tuned ridge regression, and the optimal ridge penalty stays positive. "Let it
interpolate" is a regime-dependent choice, not a universal rule.

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="Six training points and two curves that both pass through all of them. The wiggly curve has a large norm. The smooth curve is the minimum-norm fit, which is what gradient descent tends to find, and it generalizes better.">
<defs><marker id="p124d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Many fits, one chosen</text>
<text class="s m" x="20" y="40">six training points, train error 0 for both curves</text>
<path class="ln" d="M30,270 H440"/>
<path class="lw" d="M40,250 L60,222 L90,150 L128,176 L170,120 L196,214 L230,130 L264,168 L300,110 L332,210 L370,130 L400,180 L420,160"/>
<path class="lo" d="M40,262 L60,222 L95,196 L128,176 L165,200 L196,214 L230,188 L264,168 L300,196 L332,210 L370,192 L400,180 L420,176"/><circle class="fa" cx="60" cy="222" r="4"/><circle class="fa" cx="128" cy="176" r="4"/><circle class="fa" cx="196" cy="214" r="4"/><circle class="fa" cx="264" cy="168" r="4"/><circle class="fa" cx="332" cy="210" r="4"/><circle class="fa" cx="400" cy="180" r="4"/><text class="s wa" x="440" y="86" text-anchor="end">wiggly: large norm</text>
<text class="s ok" x="440" y="250" text-anchor="end">smooth: min norm</text>
<text class="s m" x="20" y="294">SGD finds the low-norm solution, not just any interpolant.</text>
</svg>
<figcaption>Both curves pass through every training point; the minimum-norm one is smoother, and that is the one gradient descent tends to find.</figcaption>
</figure>

## 6. Why big models work: implicit regularization

If a model has far more parameters than data, there are infinitely many zero-training-error
solutions. The training loss cannot choose between them. The optimizer does. This choice is
the **implicit regularization** or **implicit bias** of the algorithm.

Known pieces:

- **Minimum norm.** For linear least squares, gradient descent from the origin converges to
  the minimum-norm interpolant, which is the pseudoinverse solution. This is the solution
  whose norm Belkin plots falling after the threshold.
- **Maximum margin.** For logistic regression on separable data, gradient descent converges
  in direction to the hard-margin SVM solution (Soudry, Hoffer, Nacson, Gunasekar, Srebro,
  "The implicit bias of gradient descent on separable data", arXiv:1710.10345). No explicit
  regularization is in the objective, yet the limit is the max-margin classifier.
- **Low rank.** For matrix factorization `W = UVᵀ`, gradient descent converges to a solution
  with a small nuclear norm (Gunasekar, Woodworth, Bhojanapalli, Neyshabur, Srebro,
  "Implicit regularization in matrix factorization", arXiv:1705.09280).
- **Flat or simple minima.** Stochastic gradient noise biases towards solutions that are
  robust to small perturbations; this is a related but distinct story.

The architecture also regularizes. Convolutions share weights across positions, attention
shares across tokens, and these priors match the structure of images and text. That is why
"number of parameters" is a poor capacity measure: two models with the same parameter count
but different architecture have different effective capacity.

There is a second, more mundane reason big models work: they are easier to optimize. In the
overparameterized regime there are many descent directions and the loss is well behaved
(the PL* condition in Belkin's "Fit without fear", Acta Numerica 2021; arXiv:2105.14368).
The optimization error can go to zero in places where a smaller model would get stuck.

A caution from the theory: implicit regularization is a *sanity check, not a full
explanation* (Dar et al.). Minimum norm explains why one interpolant is chosen; it does not
by itself explain why that choice generalizes, and it can fail on adversarial covariances.

## 7. The modern deep learning perspective

Today the double-descent picture is used in three ways.

**As a diagnostic.** Plot test error against the thing you are varying (model size, epochs,
samples, weight decay) and find the peak. If you are near it, results are unstable: small
changes flip the sign of the effect, early stopping and ensembling matter, and a hyperparameter
sweep can mislead you. If you are far to the right, the classical "smaller is safer" instinct
is backwards. Nakkiran's EMC is the unifying x-axis: it depends on the model, the data *and*
the training procedure, which is why training time can produce double descent on its own.

**As a correction to "more data is always better".** It usually is, but near the threshold
it can hurt (Nakkiran et al.). The right comparison controls for capacity: a learning curve
at fixed capacity can be non-monotone, while the envelope over capacities is generally
better with more data.

**As a warning about reading curves.** Two modern examples:

- **Grokking.** In small algorithmic tasks, test accuracy can sit at chance long after train
  accuracy is perfect, then suddenly jump to perfect (Power et al., "Grokking", arXiv:2201.02177;
  Liu et al., arXiv:2205.10343). That is a delayed second descent: interpolation first, then
  generalization. The mechanism involves representation learning and weight decay, not just
  capacity.
- **Emergent abilities.** Claims that LLM abilities appear discontinuously with scale are
  partly a measurement artifact: nonlinear or discontinuous metrics (exact match, multiple
  choice grade) manufacture jumps from smooth per-token improvements (Schaeffer, Miranda,
  Koyejo, "Are emergent abilities of large language models a mirage?", NeurIPS 2023;
  arXiv:2304.15004). A double-descent-shaped curve can look like a cliff if you only plot one metric.

Scaling laws sit on the other side: in the regime we actually ship, loss falls as a power
law in model size, data and compute over many orders of magnitude (Kaplan et al.,
"Scaling laws for neural language models", arXiv:2001.08361). The U-curve's right tail, not
its minimum, is where modern models live.

**What to do in practice**

- Do not pick model size by the classical U minimum. Sweep past the interpolation peak, and
  compare points on the far side with the same training budget.
- Regularize in the overparameterized regime too. Optimal ridge does not vanish (Hastie et
  al.); weight decay, augmentation and early stopping still change where the peak is.
- Treat the critical region as unstable. Ensemble, use cross-validation, and do not trust a
  single seed near the peak.
- Distrust smooth stories about "capacity". Report the interpolation point, the norm, and
  the train error along with the test error.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Timeline: 1989 pseudo-inverse learning curves, 1992 bias-variance dilemma, 1995 Opper learning curves, 2017 random labels fit perfectly, 2019 Belkin names double descent, 2022 grokking.">
<text class="h" x="20" y="22">How the idea surfaced</text><path class="ln" d="M28,120 H452"/><circle class="fa" cx="50" cy="120" r="4"/><text class="s mono" x="50" y="104" text-anchor="middle">1989</text><text class="s m" x="50" y="146" text-anchor="middle">pseudo-inverse</text><text class="s m" x="50" y="162" text-anchor="middle">learning curves</text><circle class="fa" cx="125" cy="120" r="4"/><text class="s mono" x="125" y="100" text-anchor="middle">1992</text><text class="s m" x="125" y="176" text-anchor="middle">bias-variance</text><text class="s m" x="125" y="192" text-anchor="middle">dilemma</text><circle class="fa" cx="200" cy="120" r="4"/><text class="s mono" x="200" y="104" text-anchor="middle">1995</text><text class="s m" x="200" y="146" text-anchor="middle">Opper:</text><text class="s m" x="200" y="162" text-anchor="middle">learning curves</text><circle class="fa" cx="275" cy="120" r="4"/><text class="s mono" x="275" y="100" text-anchor="middle">2017</text><text class="s m" x="275" y="176" text-anchor="middle">random labels</text><text class="s m" x="275" y="192" text-anchor="middle">fit perfectly</text><circle class="fa" cx="350" cy="120" r="4"/><text class="s mono" x="350" y="104" text-anchor="middle">2019</text><text class="s m" x="350" y="146" text-anchor="middle">Belkin names</text><text class="s m" x="350" y="162" text-anchor="middle">double descent</text><circle class="fa" cx="425" cy="120" r="4"/><text class="s mono" x="425" y="100" text-anchor="middle">2022</text><text class="s m" x="425" y="176" text-anchor="middle">grokking</text><text class="s m" x="425" y="192" text-anchor="middle">delayed generalization</text>
</svg>
<figcaption>The idea appears in several literatures long before it gets its name.</figcaption>
</figure>

## Open questions

- Why does the peak appear in deep networks, where the mechanism is not just min-norm linear algebra?
- Is double descent universal, or does it depend on the loss and the data distribution?
- What is the right capacity measure? EMC is defined operationally (train error), which makes it hard to use before training.
- How do implicit bias and benign overfitting combine in real architectures?
- Does double descent in robust error (Nakkiran observed it with adversarial training) explain robustness gaps?

## Sources

- Belkin, Hsu, Ma, Mandal. *Reconciling modern machine learning practice and the bias-variance trade-off.* PNAS 116(32), 2019. https://arxiv.org/abs/1812.11118 · https://doi.org/10.1073/pnas.1903070116
- Belkin, Hsu, Xu. *Two models of double descent for weak features.* SIAM J. Math. Data Sci., 2020. https://arxiv.org/abs/1903.07571
- Belkin. *Fit without fear: remarkable mathematical phenomena of deep learning through the prism of interpolation.* Acta Numerica, 2021. https://arxiv.org/abs/2105.14368
- Geman, Bienenstock, Doursat. *Neural networks and the bias/variance dilemma.* Neural Computation 4(1), 1992. https://doi.org/10.1162/neco.1992.4.1.1
- Zhang, Bengio, Hardt, Recht, Vinyals. *Understanding deep learning requires rethinking generalization.* ICLR 2017. https://arxiv.org/abs/1611.03530
- Nakkiran, Kaplun, Bansal, Yang, Barak, Sutskever. *Deep double descent: where bigger models and more data hurt.* JSTAT 2021. https://arxiv.org/abs/1912.02292
- Nakkiran. *More data can hurt for linear regression: sample-wise double descent.* https://arxiv.org/abs/1912.07242
- Hastie, Montanari, Rosset, Tibshirani. *Surprises in high-dimensional ridgeless least squares interpolation.* Annals of Statistics, 2022. https://arxiv.org/abs/1903.08560
- Bartlett, Long, Lugosi, Tsigler. *Benign overfitting in linear regression.* PNAS 117(48), 2020. https://arxiv.org/abs/1906.11300
- Muthukumar, Vodrahalli, Sahai. *Harmless interpolation of noisy data in regression.* IEEE J. Sel. Areas Inf. Theory, 2020. https://arxiv.org/abs/1903.09139
- Dar, Muthukumar, Baraniuk. *A farewell to the bias-variance tradeoff? An overview of the theory of overparameterized machine learning.* https://arxiv.org/abs/2109.02355
- Mei, Montanari. *The generalization error of random features regression: precise asymptotics and the double descent curve.* CPAM 2022. https://arxiv.org/abs/1908.05355
- Neyshabur, Tomioka, Srebro. *In search of the real inductive bias.* ICLR 2015 workshop. https://arxiv.org/abs/1412.6614
- Soudry, Hoffer, Nacson, Gunasekar, Srebro. *The implicit bias of gradient descent on separable data.* https://arxiv.org/abs/1710.10345
- Gunasekar, Woodworth, Bhojanapalli, Neyshabur, Srebro. *Implicit regularization in matrix factorization.* https://arxiv.org/abs/1705.09280
- Nagarajan, Kolter. *Uniform convergence may be unable to explain generalization in deep learning.* NeurIPS 2019. https://arxiv.org/abs/1902.04742
- Jiang, Neyshabur, Mobahi, Krishnan, Bengio. *Fantastic generalization measures and where to find them.* ICLR 2020. https://arxiv.org/abs/1912.02178
- Viering, Loog. *The shape of learning curves: a review.* IEEE TPAMI 45(6), 2023. https://arxiv.org/abs/2103.10948
- Loog, Viering, Mey, Krijthe, Tax. *A brief prehistory of double descent.* PNAS 117(20), 2020. https://arxiv.org/abs/2004.04328
- Schaeffer, Khona, Robertson, Boopathy, Pistunova, Rocks, Fiete, Koyejo. *Double descent demystified.* https://arxiv.org/abs/2303.14151
- Rocks, Mehta. *Memorizing without overfitting: bias, variance, and interpolation in overparameterized models.* Phys. Rev. Research 4, 2022. https://arxiv.org/abs/2010.13933
- Power, Burda, Edwards, Babuschkin, Misra. *Grokking: generalization beyond overfitting on small algorithmic datasets.* https://arxiv.org/abs/2201.02177
- Liu, Kitouni, Nolte, Michaud, Tegmark, Williams. *Towards understanding grokking: an effective theory of representation learning.* NeurIPS 2022. https://arxiv.org/abs/2205.10343
- Schaeffer, Miranda, Koyejo. *Are emergent abilities of large language models a mirage?* NeurIPS 2023. https://arxiv.org/abs/2304.15004
- Kaplan, McCandlish, Henighan, Brown, Chess, Child, Gray, Radford, Wu, Amodei. *Scaling laws for neural language models.* https://arxiv.org/abs/2001.08361
