# 191 — Big-O, Big-Theta, Big-Omega notation

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Three asymptotic notations describe how an algorithm's running time (or memory) grows as the input grows. The letter in each notation is the key: **O** (for German *Ordnung*, "order") is an **upper bound**, **Omega** is a **lower bound**, and **Theta** is a **tight** bound (both at once). All three come from the Bachmann–Landau family, proposed by Paul Bachmann in 1894 and extended by Edmund Landau in 1909. The shared rule is the same: we drop constants and lower-order terms because they matter far less than the dominant growth term when n is large — "the difference between n and 2n is nothing compared to the difference between n and n²." Formally, `f = O(g)` means `|f(x)| ≤ c·|g(x)|` for some constant `c`; `f = Ω(g)` means `|f(x)| ≥ c·|g(x)|` for some constant `c`; `f = Θ(g)` means both — equivalently, the ratio `f/g` is bounded between two constants. Wikipedia's crisp summary: "While all three statements are true, progressively more information is contained in each." In practice, Big O is the default tool (upper bounds are easy to prove and are all a user needs to know a solution is "fast enough"), Big Omega is a lower bound (harder, says the algorithm is at least this slow), and Big Theta is the tight answer (at both bounds). The worked simplification on the Theta page — `3n² + 4n + 5` simplifies to `Θ(n²)` because the n² term dominates and constants/lower-order terms are omitted — is the everyday mechanic you use when reading or writing a complexity claim.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Three small plots. Big O: past n0 the curve f stays under c times g. Big Omega: past n0 f stays over c times g. Big Theta: past n0 f stays between c times g and C times g."><title>Three small plots. Big O: past n0 the curve f stays under c times g. Big Omega: past n0 f stays over c times g. Big Theta: past n0 f stays between c times g and C times g.</title><desc>Past the point n₀, Big O caps f from above, Big Ω holds it up from below, and Big Θ squeezes it from both sides.</desc>
<text class="h" x="76" y="24" text-anchor="middle">Big O</text>
<text class="s m" x="76" y="42" text-anchor="middle">upper bound</text>
<path class="ln" d="M24,170 H132"/>
<path class="ln" d="M24,170 V52"/>
<path class="gr dash" d="M96.3,170 V60"/>
<text class="s m" x="96.3" y="186" text-anchor="middle">n₀</text>
<text class="s m" x="128" y="186" text-anchor="end">n</text>
<path class="ln dash" d="M24,161.2 L26.6,161 L29.2,160.6 L31.8,160 L34.4,159.3 L37,158.4 L39.6,157.4 L42.2,156.2 L44.8,154.9 L47.4,153.5 L50,152 L52.6,150.4 L55.2,148.7 L57.8,146.9 L60.4,145 L63,142.9 L65.6,140.8 L68.2,138.6 L70.8,136.3 L73.4,133.9 L76,131.4 L78.6,128.8 L81.2,126.2 L83.8,123.4 L86.4,120.6 L89,117.7 L91.6,114.7 L94.2,111.6 L96.8,108.4 L99.4,105.2 L102,101.8 L104.6,98.4 L107.2,95 L109.8,91.4 L112.4,87.8 L115,84.1 L117.6,80.3 L120.2,76.4 L122.8,72.5 L125.4,68.5 L128,64.4"/>
<text class="s m" x="133" y="68.4">c·g</text>
<path class="la" d="M24,137 L26.6,134.8 L29.2,132.6 L31.8,130.6 L34.4,128.9 L37,127.4 L39.6,126.2 L42.2,125.4 L44.8,125 L47.4,124.8 L50,124.9 L52.6,125.2 L55.2,125.7 L57.8,126.2 L60.4,126.6 L63,126.9 L65.6,127.1 L68.2,127 L70.8,126.5 L73.4,125.8 L76,124.7 L78.6,123.2 L81.2,121.5 L83.8,119.6 L86.4,117.4 L89,115.2 L91.6,112.9 L94.2,110.8 L96.8,108.7 L99.4,107 L102,105.4 L104.6,104.2 L107.2,103.4 L109.8,102.9 L112.4,102.7 L115,102.8 L117.6,103.1 L120.2,103.5 L122.8,104 L125.4,104.4 L128,104.8"/>
<text class="s ac" x="133" y="108.8">f</text>
<text class="s" x="76" y="208" text-anchor="middle">f ≤ c·g</text>
<text class="h" x="226" y="24" text-anchor="middle">Big Ω</text>
<text class="s m" x="226" y="42" text-anchor="middle">lower bound</text>
<path class="ln" d="M174,170 H282"/>
<path class="ln" d="M174,170 V52"/>
<path class="gr dash" d="M246.3,170 V60"/>
<text class="s m" x="246.3" y="186" text-anchor="middle">n₀</text>
<text class="s m" x="278" y="186" text-anchor="end">n</text>
<path class="ln dash" d="M174,167.8 L176.6,167.7 L179.2,167.5 L181.8,167.2 L184.4,166.9 L187,166.5 L189.6,166 L192.2,165.4 L194.8,164.8 L197.4,164.1 L200,163.4 L202.6,162.7 L205.2,161.8 L207.8,161 L210.4,160 L213,159.1 L215.6,158.1 L218.2,157 L220.8,155.9 L223.4,154.8 L226,153.6 L228.6,152.4 L231.2,151.1 L233.8,149.8 L236.4,148.4 L239,147 L241.6,145.6 L244.2,144.1 L246.8,142.6 L249.4,141.1 L252,139.5 L254.6,137.8 L257.2,136.2 L259.8,134.5 L262.4,132.8 L265,131 L267.6,129.2 L270.2,127.3 L272.8,125.5 L275.4,123.5 L278,121.6"/>
<text class="s m" x="283" y="125.6">c·g</text>
<path class="la" d="M174,137 L176.6,134.8 L179.2,132.6 L181.8,130.6 L184.4,128.9 L187,127.4 L189.6,126.2 L192.2,125.4 L194.8,125 L197.4,124.8 L200,124.9 L202.6,125.2 L205.2,125.7 L207.8,126.2 L210.4,126.6 L213,126.9 L215.6,127.1 L218.2,127 L220.8,126.5 L223.4,125.8 L226,124.7 L228.6,123.2 L231.2,121.5 L233.8,119.6 L236.4,117.4 L239,115.2 L241.6,112.9 L244.2,110.8 L246.8,108.7 L249.4,107 L252,105.4 L254.6,104.2 L257.2,103.4 L259.8,102.9 L262.4,102.7 L265,102.8 L267.6,103.1 L270.2,103.5 L272.8,104 L275.4,104.4 L278,104.8"/>
<text class="s ac" x="283" y="108.8">f</text>
<text class="s" x="226" y="208" text-anchor="middle">f ≥ c·g</text>
<text class="h" x="376" y="24" text-anchor="middle">Big Θ</text>
<text class="s m" x="376" y="42" text-anchor="middle">tight bound</text>
<path class="ln" d="M324,170 H432"/>
<path class="ln" d="M324,170 V52"/>
<path class="gr dash" d="M396.3,170 V60"/>
<text class="s m" x="396.3" y="186" text-anchor="middle">n₀</text>
<text class="s m" x="428" y="186" text-anchor="end">n</text>
<path class="ln dash" d="M324,161.2 L326.6,161 L329.2,160.6 L331.8,160 L334.4,159.3 L337,158.4 L339.6,157.4 L342.2,156.2 L344.8,154.9 L347.4,153.5 L350,152 L352.6,150.4 L355.2,148.7 L357.8,146.9 L360.4,145 L363,142.9 L365.6,140.8 L368.2,138.6 L370.8,136.3 L373.4,133.9 L376,131.4 L378.6,128.8 L381.2,126.2 L383.8,123.4 L386.4,120.6 L389,117.7 L391.6,114.7 L394.2,111.6 L396.8,108.4 L399.4,105.2 L402,101.8 L404.6,98.4 L407.2,95 L409.8,91.4 L412.4,87.8 L415,84.1 L417.6,80.3 L420.2,76.4 L422.8,72.5 L425.4,68.5 L428,64.4"/>
<text class="s m" x="433" y="68.4">C·g</text>
<path class="ln dash" d="M324,167.8 L326.6,167.7 L329.2,167.5 L331.8,167.2 L334.4,166.9 L337,166.5 L339.6,166 L342.2,165.4 L344.8,164.8 L347.4,164.1 L350,163.4 L352.6,162.7 L355.2,161.8 L357.8,161 L360.4,160 L363,159.1 L365.6,158.1 L368.2,157 L370.8,155.9 L373.4,154.8 L376,153.6 L378.6,152.4 L381.2,151.1 L383.8,149.8 L386.4,148.4 L389,147 L391.6,145.6 L394.2,144.1 L396.8,142.6 L399.4,141.1 L402,139.5 L404.6,137.8 L407.2,136.2 L409.8,134.5 L412.4,132.8 L415,131 L417.6,129.2 L420.2,127.3 L422.8,125.5 L425.4,123.5 L428,121.6"/>
<text class="s m" x="433" y="125.6">c·g</text>
<path class="la" d="M324,137 L326.6,134.8 L329.2,132.6 L331.8,130.6 L334.4,128.9 L337,127.4 L339.6,126.2 L342.2,125.4 L344.8,125 L347.4,124.8 L350,124.9 L352.6,125.2 L355.2,125.7 L357.8,126.2 L360.4,126.6 L363,126.9 L365.6,127.1 L368.2,127 L370.8,126.5 L373.4,125.8 L376,124.7 L378.6,123.2 L381.2,121.5 L383.8,119.6 L386.4,117.4 L389,115.2 L391.6,112.9 L394.2,110.8 L396.8,108.7 L399.4,107 L402,105.4 L404.6,104.2 L407.2,103.4 L409.8,102.9 L412.4,102.7 L415,102.8 L417.6,103.1 L420.2,103.5 L422.8,104 L425.4,104.4 L428,104.8"/>
<text class="s ac" x="433" y="108.8">f</text>
<text class="s" x="376" y="208" text-anchor="middle">both</text>
<text class="s m" x="240" y="232" text-anchor="middle">all three only care about n past n₀</text>
</svg>
<figcaption>Past the point n₀, Big O caps f from above, Big Ω holds it up from below, and Big Θ squeezes it from both sides.</figcaption>
</figure>

## Deep reads

### Source 1: Wikipedia — Big O notation
**URL:** https://en.wikipedia.org/wiki/Big_O_notation
- "In computer science, big O notation is used to classify algorithms by how their run time or space requirements grow with the input."
- "A description of a function in terms of big O notation only provides an upper bound on the growth rate of the function."
- "The number [c] is called the implied constant because it is normally not specified."
- "In most applications, one chooses the function g appearing within the argument of the big O to be as simple a form as possible, omitting constant factors and lower order terms."
- "Bachmann proposed the notation in 1894 and Landau extended it in 1909."
- "While all three statements are true, progressively more information is contained in each."

<figure class="dg">
<svg viewBox="0 0 440 268" role="img" aria-label="Bars for n equal 10, 100 and 1000. The 3n squared part is 87.0, 98.7 and 99.9 percent of f(n) equal 3n squared plus 4n plus 5; the 4n plus 5 part shrinks to a sliver."><title>Bars for n equal 10, 100 and 1000. The 3n squared part is 87.0, 98.7 and 99.9 percent of f(n) equal 3n squared plus 4n plus 5; the 4n plus 5 part shrinks to a sliver.</title><desc>As n grows, the 4n + 5 part becomes a sliver, which is why it is dropped and only the n² term is kept.</desc>
<text class="h" x="220" y="22" text-anchor="middle">f(n) = 3n² + 4n + 5</text>
<text class="s m" x="220" y="40" text-anchor="middle">share of f(n) that comes from 3n²</text>
<text class="s" x="40" y="72">n = 10: f = 345</text>
<rect class="bxa" x="40" y="80" width="313" height="22"/>
<rect class="bxw" x="353" y="80" width="47" height="22"/>
<text class="s" x="48" y="96">3n² = 87.0%</text>
<text class="s" x="40" y="134">n = 100: f = 30,405</text>
<rect class="bxa" x="40" y="142" width="355.2" height="22"/>
<rect class="bxw" x="395.2" y="142" width="4.8" height="22"/>
<text class="s" x="48" y="158">3n² = 98.7%</text>
<text class="s" x="40" y="196">n = 1,000: f = 3,004,005</text>
<rect class="bxa" x="40" y="204" width="359.5" height="22"/>
<rect class="bxw" x="399.5" y="204" width="1.5" height="22"/>
<text class="s" x="48" y="220">3n² = 99.9%</text>
<rect class="bxa" x="40" y="246" width="14" height="12"/>
<text class="s" x="60" y="257">3n²</text>
<rect class="bxw" x="130" y="246" width="14" height="12"/>
<text class="s" x="150" y="257">4n + 5 (lower-order part)</text>
</svg>
<figcaption>As n grows, the 4n + 5 part becomes a sliver, which is why it is dropped and only the n² term is kept.</figcaption>
</figure>

### Source 2: Wikipedia — Big Omega notation
**URL:** https://en.wikipedia.org/wiki/Big_Omega_notation
- "Big Omega notation ... describes a function's growth rate as an asymptotic lower bound."
- `f(x) = Ω(g(x))` if `|f(x)| ≥ c·|g(x)|` for some positive constant `c`.
- Table of common classes, e.g. exponential row: "Finding the (exact) solution to the travelling salesman problem using dynamic programming."

### Source 3: Wikipedia — Theta notation
**URL:** https://en.wikipedia.org/wiki/Theta_notation
- "Big Theta notation ... describes a function's growth rate as a tight asymptotic bound."
- "If g is also never zero ... an equivalent definition is that the ratio f/g is bounded, i.e., ... c·g(x) ≤ |f(x)| ≤ C·g(x)."
- Worked example: "Let f(n) = 3n² + 4n + 5 ... Omitting this factor results in the simplified form [Θ(n²)]."
- "In computer science it is common to define big Theta as also defining a set of functions."

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Plot of f(n) equal 3n squared plus 4n plus 5 for n from 0 to 10, drawn between 3n squared and 4n squared. They meet at n equal 5 where both are 100; from there on f stays between the two curves."><title>Plot of f(n) equal 3n squared plus 4n plus 5 for n from 0 to 10, drawn between 3n squared and 4n squared. They meet at n equal 5 where both are 100; from there on f stays between the two curves.</title><desc>From n₀ = 5 on, 3n² ≤ f(n) ≤ 4n², so f = Θ(n²) with c = 3 and C = 4.</desc>
<text class="h" x="240" y="22" text-anchor="middle">Θ(n²): f is squeezed between 3n² and 4n²</text>
<path class="ln" d="M56,250 H404"/>
<path class="ln" d="M56,250 V40.0"/>
<path class="ln" d="M56,250 v5"/>
<text class="s m" x="56" y="268" text-anchor="middle">0</text>
<path class="ln" d="M226,250 v5"/>
<text class="s m" x="226" y="268" text-anchor="middle">5</text>
<path class="ln" d="M396,250 v5"/>
<text class="s m" x="396" y="268" text-anchor="middle">10</text>
<path class="ln" d="M51,250 h5"/>
<text class="s m" x="48" y="254" text-anchor="end">0</text>
<path class="ln" d="M51,200 h5"/>
<text class="s m" x="48" y="204" text-anchor="end">100</text>
<path class="ln" d="M51,150 h5"/>
<text class="s m" x="48" y="154" text-anchor="end">200</text>
<path class="ln" d="M51,100 h5"/>
<text class="s m" x="48" y="104" text-anchor="end">300</text>
<path class="ln" d="M51,50 h5"/>
<text class="s m" x="48" y="54" text-anchor="end">400</text>
<text class="s m" x="396" y="284" text-anchor="end">n</text>
<path class="gr dash" d="M226,250 V50"/>
<path class="ln dash" d="M56,250 L59.4,250 L62.8,249.9 L66.2,249.8 L69.6,249.7 L73,249.5 L76.4,249.3 L79.8,249 L83.2,248.7 L86.6,248.4 L90,248 L93.4,247.6 L96.8,247.1 L100.2,246.6 L103.6,246.1 L107,245.5 L110.4,244.9 L113.8,244.2 L117.2,243.5 L120.6,242.8 L124,242 L127.4,241.2 L130.8,240.3 L134.2,239.4 L137.6,238.5 L141,237.5 L144.4,236.5 L147.8,235.4 L151.2,234.3 L154.6,233.2 L158,232 L161.4,230.8 L164.8,229.5 L168.2,228.2 L171.6,226.9 L175,225.5 L178.4,224.1 L181.8,222.6 L185.2,221.1 L188.6,219.6 L192,218 L195.4,216.4 L198.8,214.7 L202.2,213 L205.6,211.3 L209,209.5 L212.4,207.7 L215.8,205.8 L219.2,203.9 L222.6,202 L226,200 L229.4,198 L232.8,195.9 L236.2,193.8 L239.6,191.7 L243,189.5 L246.4,187.3 L249.8,185 L253.2,182.7 L256.6,180.4 L260,178 L263.4,175.6 L266.8,173.1 L270.2,170.6 L273.6,168.1 L277,165.5 L280.4,162.9 L283.8,160.2 L287.2,157.5 L290.6,154.8 L294,152 L297.4,149.2 L300.8,146.3 L304.2,143.4 L307.6,140.5 L311,137.5 L314.4,134.5 L317.8,131.4 L321.2,128.3 L324.6,125.2 L328,122 L331.4,118.8 L334.8,115.5 L338.2,112.2 L341.6,108.9 L345,105.5 L348.4,102.1 L351.8,98.6 L355.2,95.1 L358.6,91.6 L362,88 L365.4,84.4 L368.8,80.7 L372.2,77 L375.6,73.3 L379,69.5 L382.4,65.7 L385.8,61.8 L389.2,57.9 L392.6,54 L396,50"/>
<path class="ln dash" d="M56,250 L59.4,250 L62.8,249.9 L66.2,249.9 L69.6,249.8 L73,249.6 L76.4,249.5 L79.8,249.3 L83.2,249 L86.6,248.8 L90,248.5 L93.4,248.2 L96.8,247.8 L100.2,247.5 L103.6,247.1 L107,246.6 L110.4,246.2 L113.8,245.7 L117.2,245.1 L120.6,244.6 L124,244 L127.4,243.4 L130.8,242.7 L134.2,242.1 L137.6,241.4 L141,240.6 L144.4,239.9 L147.8,239.1 L151.2,238.2 L154.6,237.4 L158,236.5 L161.4,235.6 L164.8,234.6 L168.2,233.7 L171.6,232.7 L175,231.6 L178.4,230.6 L181.8,229.5 L185.2,228.3 L188.6,227.2 L192,226 L195.4,224.8 L198.8,223.5 L202.2,222.3 L205.6,221 L209,219.6 L212.4,218.3 L215.8,216.9 L219.2,215.4 L222.6,214 L226,212.5 L229.4,211 L232.8,209.4 L236.2,207.9 L239.6,206.3 L243,204.6 L246.4,203 L249.8,201.3 L253.2,199.5 L256.6,197.8 L260,196 L263.4,194.2 L266.8,192.3 L270.2,190.5 L273.6,188.6 L277,186.6 L280.4,184.7 L283.8,182.7 L287.2,180.6 L290.6,178.6 L294,176.5 L297.4,174.4 L300.8,172.2 L304.2,170.1 L307.6,167.9 L311,165.6 L314.4,163.4 L317.8,161.1 L321.2,158.7 L324.6,156.4 L328,154 L331.4,151.6 L334.8,149.1 L338.2,146.7 L341.6,144.2 L345,141.6 L348.4,139.1 L351.8,136.5 L355.2,133.8 L358.6,131.2 L362,128.5 L365.4,125.8 L368.8,123 L372.2,120.3 L375.6,117.5 L379,114.6 L382.4,111.8 L385.8,108.9 L389.2,105.9 L392.6,103 L396,100"/>
<path class="la" d="M56,247.5 L59.4,247.3 L62.8,247 L66.2,246.8 L69.6,246.5 L73,246.1 L76.4,245.8 L79.8,245.4 L83.2,244.9 L86.6,244.5 L90,244 L93.4,243.5 L96.8,242.9 L100.2,242.4 L103.6,241.8 L107,241.1 L110.4,240.5 L113.8,239.8 L117.2,239 L120.6,238.3 L124,237.5 L127.4,236.7 L130.8,235.8 L134.2,235 L137.6,234.1 L141,233.1 L144.4,232.2 L147.8,231.2 L151.2,230.1 L154.6,229.1 L158,228 L161.4,226.9 L164.8,225.7 L168.2,224.6 L171.6,223.4 L175,222.1 L178.4,220.9 L181.8,219.6 L185.2,218.2 L188.6,216.9 L192,215.5 L195.4,214.1 L198.8,212.6 L202.2,211.2 L205.6,209.7 L209,208.1 L212.4,206.6 L215.8,205 L219.2,203.3 L222.6,201.7 L226,200 L229.4,198.3 L232.8,196.5 L236.2,194.8 L239.6,193 L243,191.1 L246.4,189.3 L249.8,187.4 L253.2,185.4 L256.6,183.5 L260,181.5 L263.4,179.5 L266.8,177.4 L270.2,175.4 L273.6,173.3 L277,171.1 L280.4,169 L283.8,166.8 L287.2,164.5 L290.6,162.3 L294,160 L297.4,157.7 L300.8,155.3 L304.2,153 L307.6,150.6 L311,148.1 L314.4,145.7 L317.8,143.2 L321.2,140.6 L324.6,138.1 L328,135.5 L331.4,132.9 L334.8,130.2 L338.2,127.6 L341.6,124.9 L345,122.1 L348.4,119.4 L351.8,116.6 L355.2,113.7 L358.6,110.9 L362,108 L365.4,105.1 L368.8,102.1 L372.2,99.2 L375.6,96.2 L379,93.1 L382.4,90.1 L385.8,87 L389.2,83.8 L392.6,80.7 L396,77.5"/>
<text class="s m" x="402" y="54">4n²</text>
<text class="s ac" x="402" y="81.5">f(n)</text>
<text class="s m" x="402" y="104">3n²</text>
<circle class="fa" cx="226" cy="200" r="4"/>
<text class="s" x="218" y="188" text-anchor="end">n = 5: f = 4n² = 100</text>
<text class="s m" x="232" y="242">n₀ = 5</text>
</svg>
<figcaption>From n₀ = 5 on, 3n² ≤ f(n) ≤ 4n², so f = Θ(n²) with c = 3 and C = 4.</figcaption>
</figure>

## The single fact

**Big O = upper bound, Big Omega = lower bound, Big Theta = tight (two-sided) bound; all three drop constants and lower-order terms, and "while all three statements are true, progressively more information is contained in each" (O ⊂ Θ ⊂ Ω in information content).**

## What is still missing

- A worked interview-style problem (e.g., "what is the complexity of this loop?") — lab work, not report text.
- The little-o / little-omega strict variants (strictly smaller/greater, not just bounded).
- The P vs NP and "tractability" story (item 192).
- The next item: complexity classes, time vs space, trade-offs.

## Next targets

- Item 192: "Complexity classes, time vs space, trade-offs"
