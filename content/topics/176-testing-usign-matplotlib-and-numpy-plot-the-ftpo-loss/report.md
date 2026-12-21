# 176 — Testing: usign matplotlib and numpy plot the ftpo loss.

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

This is the last leaf of the Plotting branch (matplotlib → seaborn → plotly) and the testing leaf: it validates that a numpy+matplotlib script can compute and draw the FTPO loss — the loss function of Final Token Preference Optimization (FTPO), the fine-tuning method introduced in the Antislop paper (Paech, Roush, Goldfeder, Shwartz-Ziv, 2025) to suppress LLM repetitive output ("slop") with minimal quality loss. FTPO is what the paper calls "a training method that permanently suppresses unwanted patterns with minimal degradation to model output": it trains on single continuation tokens at the end of an inference trace — one rejected token (the first token of the banned phrase) versus a set of chosen alternative tokens — and its loss is defined in three parts (Section 5.2 of the paper). The preference term pushes chosen logits above the rejected logit by margin m: ℒ_pref = Σ_{c∈C} w_c · softplus(m - Δ_c) / Σ_{c∈C} w_c, where Δ_c = y[c] - y[r] is the logit gap and w_c = clamp((m - Δ_c)/m, 0, 1) disables the loss once the margin is achieved. The target regularization tethers the chosen and rejected logits ("target tokens") to their reference values with an MSE loss that has a grace bandwidth τ_target — "a zero-penalty window τ_target allows these logits initial freedom to move" — ℒ_target = (1/|T|) Σ_{j∈T} max(|y[j] - y_ref[j]| - τ_target, 0)². The non-target regularization anchors the remaining vocabulary: ℒ_nontarget = (1/|N|) Σ_{j∈N} (y[j] - y_ref[j])². The total is ℒ_FTPO = ℒ_pref + λ_target ℒ_target + λ_nontarget ℒ_nontarget. The paper works in logit space rather than probability space: "By using MSE loss on logits instead, we avoid this collateral pressure, localizing updates to just the logits we care about." The implementation (auto-antislop) makes these concrete with defaults — fypo_beta = 0.1 (scale on the pref loss), fypo_lambda_mse_target_tokenwise = 0.05 (target MSE strength), fypo_tau_mse_target_tokenwise = 0.5 (grace bandwidth before loss kicks in), fypo_lambda_mse = 0.4 (non-target MSE), and fypo_clip_epsilon_logits = 2 (margin at which the pref loss turns off) — and evaluates on gemma-3-12b: "FTPO achieves 90% suppression with <1% quality loss, while DPO achieves 80% suppression with 15% quality degradation." For the testing step itself, the pattern is canonical gradient-descent plotting: keep a `losses` list, append the loss per epoch, then plot with numpy frames and matplotlib — as PyImageSearch writes it: `plt.plot(np.arange(0, args["epochs"]), losses); plt.title("Training Loss"); plt.xlabel("Epoch #"); plt.ylabel("Loss")` — because the loss curve is the visual declaration that the weight matrix is "being updated in a manner that allows the classifier to learn from the training data." The FTPO loss surface the plot draws has three components instead of one, but the mechanism is the same:
compute the loss, record it, plot it. The branch closes on this test: every chart from bar chart (item 166) to interactivity (item 173) to production forms (item 174) to deception (item 175) leads to this final check that the plot loads what it must load.

<figure class="dg">
<svg viewBox="0 0 400 422" role="img" aria-label="Logits of one step: the rejected token r, four chosen tokens c1 to c4, and the rest of the vocab N. The preference term pushes each chosen logit up to y[r] plus m, the target term holds T equals C plus r near the reference with a free band tau 0.5, the non-target term holds N near the reference, and the total adds them with weights 0.05 and 0.4."><title>Logits of one step: the rejected token r, four chosen tokens c1 to c4, and the rest of the vocab N. The preference term pushes each chosen logit up to y[r] plus m, the target term holds T equals C plus r near the reference with a free band tau 0.5, the non-target term holds N near the reference, and the total adds them with weights 0.05 and 0.4.</title><desc>One step of FTPO: the preference term works on C against r, and two MSE terms (repo default weights) hold the target and non-target logits near the reference.</desc>
<defs><marker id="d175a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="200" y="18" text-anchor="middle" class="s m">one next-token step: logits y over the vocab</text>
<path class="ln" d="M25,170H385"/>
<rect class="bxw" x="30" y="80" width="20" height="90" rx="2"/>
<text x="40" y="186" text-anchor="middle" class="s">r</text>
<rect class="bxa" x="60" y="110" width="20" height="60" rx="2"/>
<text x="70" y="186" text-anchor="middle" class="s">c₁</text>
<rect class="bxa" x="90" y="118" width="20" height="52" rx="2"/>
<text x="100" y="186" text-anchor="middle" class="s">c₂</text>
<rect class="bxa" x="120" y="125" width="20" height="45" rx="2"/>
<text x="130" y="186" text-anchor="middle" class="s">c₃</text>
<rect class="bxa" x="150" y="134" width="20" height="36" rx="2"/>
<text x="160" y="186" text-anchor="middle" class="s">c₄</text>
<rect class="bx" x="220" y="144" width="20" height="26" rx="2"/>
<rect class="bx" x="250" y="156" width="20" height="14" rx="2"/>
<rect class="bx" x="280" y="140" width="20" height="30" rx="2"/>
<rect class="bx" x="310" y="160" width="20" height="10" rx="2"/>
<rect class="bx" x="340" y="150" width="20" height="20" rx="2"/>
<text x="375" y="164" text-anchor="middle" class="s m">…</text>
<path class="la dash" d="M28,46H178"/>
<text x="186" y="50" class="s ac">goal for each c: y[r] + m</text>
<path class="la" d="M70,107V52" marker-end="url(#d175a2)"/>
<path class="la" d="M100,115V52" marker-end="url(#d175a2)"/>
<path class="la" d="M130,122V52" marker-end="url(#d175a2)"/>
<path class="la" d="M160,131V52" marker-end="url(#d175a2)"/>
<path class="ln" d="M30,194V200H170V194"/>
<text x="100" y="216" text-anchor="middle" class="s">T = C ∪ {r}: target</text>
<path class="ln" d="M220,194V200H380V194"/>
<text x="300" y="216" text-anchor="middle" class="s">N: every other token</text>
<rect class="bxa" x="10" y="236" width="380" height="40" rx="4"/>
<text x="20" y="252" class="s">ℒ_pref  (C against r)</text>
<text x="20" y="269" class="s m">push each gap Δ_c = y[c] − y[r] up to m = 2</text>
<rect class="bx" x="10" y="284" width="380" height="40" rx="4"/>
<text x="20" y="300" class="s">ℒ_target  (tokens in T)  × λ 0.05</text>
<text x="20" y="317" class="s m">MSE to y_ref, free while |y − y_ref| ≤ τ = 0.5</text>
<rect class="bx" x="10" y="332" width="380" height="40" rx="4"/>
<text x="20" y="348" class="s">ℒ_nontarget  (tokens in N)  × λ 0.4</text>
<text x="20" y="365" class="s m">MSE to y_ref: keep the rest of the vocab still</text>
<rect class="bxo" x="10" y="384" width="380" height="28" rx="4"/>
<text x="200" y="403" text-anchor="middle" class="s">ℒ_FTPO = ℒ_pref + 0.05·ℒ_target + 0.4·ℒ_nontarget</text>
</svg>
<figcaption>One step of FTPO: the preference term works on C against r, and two MSE terms (repo default weights) hold the target and non-target logits near the reference.</figcaption>
</figure>

## Deep reads

### Source 1: Antislop — Paech, Roush, Goldfeder, Shwartz-Ziv (arXiv:2510.15061v2)
**URL:** https://arxiv.org/html/2510.15061v2 (abstract: https://arxiv.org/abs/2510.15061)
- "We develop Final Token Preference Optimization (FTPO), a training method that permanently suppresses unwanted patterns with minimal degradation to model output."
- FTPO trains on a single continuation token: "A final-token preference pair consists of three parts: (1) The prompt... (2) A single rejected continuation token, corresponding to the first token of the banned sequence. (3) A set of chosen coherent alternative continuation tokens."
- Pref loss: ℒ_pref = Σ_{c∈C} w_c · softplus(m - Δ_c) / Σ_{c∈C} w_c, where Δ_c = y[c] - y[r] is the logit gap and w_c = clamp((m - Δ_c)/m, 0, 1) "deactivates the loss when the margin is achieved."

<figure class="dg">
<svg viewBox="0 0 400 280" role="img" aria-label="Per-token preference loss against the logit gap, m equals 2. Plain softplus of m minus gap falls slowly and never reaches zero; times the weight w it falls faster and is exactly zero from gap 2 on. At gap 1 the values are 1.31 and 0.66."><title>Per-token preference loss against the logit gap, m equals 2. Plain softplus of m minus gap falls slowly and never reaches zero; times the weight w it falls faster and is exactly zero from gap 2 on. At gap 1 the values are 1.31 and 0.66.</title><desc>With m = 2 the weight w_c halves the loss at Δ = 1 and switches it off once the chosen token leads by 2 logits.</desc>
<defs><marker id="d175b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M55,230H382" marker-end="url(#d175b1)"/>
<path class="ln" d="M55,230V44" marker-end="url(#d175b1)"/>
<path class="ln" d="M55.0,230V234"/>
<text x="55" y="247" text-anchor="middle" class="s m">−2</text>
<path class="ln" d="M108.3,230V234"/>
<text x="108.333" y="247" text-anchor="middle" class="s m">−1</text>
<path class="ln" d="M161.7,230V234"/>
<text x="161.667" y="247" text-anchor="middle" class="s m">0</text>
<path class="ln" d="M215.0,230V234"/>
<text x="215" y="247" text-anchor="middle" class="s m">1</text>
<path class="ln" d="M268.3,230V234"/>
<text x="268.333" y="247" text-anchor="middle" class="s m">2</text>
<path class="ln" d="M321.7,230V234"/>
<text x="321.667" y="247" text-anchor="middle" class="s m">3</text>
<path class="ln" d="M375.0,230V234"/>
<text x="375" y="247" text-anchor="middle" class="s m">4</text>
<path class="ln" d="M51,230H55"/>
<text x="46" y="234" text-anchor="end" class="s m">0</text>
<path class="ln" d="M51,190H55"/>
<text x="46" y="194" text-anchor="end" class="s m">1</text>
<path class="ln" d="M51,150H55"/>
<text x="46" y="154" text-anchor="end" class="s m">2</text>
<path class="ln" d="M51,110H55"/>
<text x="46" y="114" text-anchor="end" class="s m">3</text>
<path class="ln" d="M51,70H55"/>
<text x="46" y="74" text-anchor="end" class="s m">4</text>
<text x="215" y="268" text-anchor="middle" class="s">Δ_c = y[c] − y[r]  (logit gap)</text>
<path class="ln dash" d="M55.0,69.3 L57.7,71.2 L60.3,73.2 L63.0,75.2 L65.7,77.1 L68.3,79.1 L71.0,81.0 L73.7,83.0 L76.3,84.9 L79.0,86.9 L81.7,88.8 L84.3,90.7 L87.0,92.7 L89.7,94.6 L92.3,96.6 L95.0,98.5 L97.7,100.4 L100.3,102.3 L103.0,104.2 L105.7,106.1 L108.3,108.1 L111.0,110.0 L113.7,111.9 L116.3,113.8 L119.0,115.6 L121.7,117.5 L124.3,119.4 L127.0,121.3 L129.7,123.1 L132.3,125.0 L135.0,126.8 L137.7,128.7 L140.3,130.5 L143.0,132.4 L145.7,134.2 L148.3,136.0 L151.0,137.8 L153.7,139.6 L156.3,141.4 L159.0,143.2 L161.7,144.9 L164.3,146.7 L167.0,148.4 L169.7,150.2 L172.3,151.9 L175.0,153.6 L177.7,155.3 L180.3,157.0 L183.0,158.6 L185.7,160.3 L188.3,161.9 L191.0,163.6 L193.7,165.2 L196.3,166.8 L199.0,168.4 L201.7,169.9 L204.3,171.5 L207.0,173.0 L209.7,174.5 L212.3,176.0 L215.0,177.5 L217.7,178.9 L220.3,180.4 L223.0,181.8 L225.7,183.2 L228.3,184.5 L231.0,185.9 L233.7,187.2 L236.3,188.5 L239.0,189.8 L241.7,191.0 L244.3,192.3 L247.0,193.5 L249.7,194.7 L252.3,195.8 L255.0,197.0 L257.7,198.1 L260.3,199.2 L263.0,200.2 L265.7,201.3 L268.3,202.3 L271.0,203.3 L273.7,204.2 L276.3,205.2 L279.0,206.1 L281.7,207.0 L284.3,207.8 L287.0,208.7 L289.7,209.5 L292.3,210.3 L295.0,211.0 L297.7,211.8 L300.3,212.5 L303.0,213.2 L305.7,213.9 L308.3,214.5 L311.0,215.2 L313.7,215.8 L316.3,216.4 L319.0,216.9 L321.7,217.5 L324.3,218.0 L327.0,218.5 L329.7,219.0 L332.3,219.5 L335.0,219.9 L337.7,220.4 L340.3,220.8 L343.0,221.2 L345.7,221.6 L348.3,221.9 L351.0,222.3 L353.7,222.6 L356.3,223.0 L359.0,223.3 L361.7,223.6 L364.3,223.9 L367.0,224.2 L369.7,224.4 L372.3,224.7 L375.0,224.9"/>
<path class="la" d="M55.0,69.3 L57.7,71.2 L60.3,73.2 L63.0,75.2 L65.7,77.1 L68.3,79.1 L71.0,81.0 L73.7,83.0 L76.3,84.9 L79.0,86.9 L81.7,88.8 L84.3,90.7 L87.0,92.7 L89.7,94.6 L92.3,96.6 L95.0,98.5 L97.7,100.4 L100.3,102.3 L103.0,104.2 L105.7,106.1 L108.3,108.1 L111.0,110.0 L113.7,111.9 L116.3,113.8 L119.0,115.6 L121.7,117.5 L124.3,119.4 L127.0,121.3 L129.7,123.1 L132.3,125.0 L135.0,126.8 L137.7,128.7 L140.3,130.5 L143.0,132.4 L145.7,134.2 L148.3,136.0 L151.0,137.8 L153.7,139.6 L156.3,141.4 L159.0,143.2 L161.7,144.9 L164.3,148.8 L167.0,152.5 L169.7,156.1 L172.3,159.7 L175.0,163.1 L177.7,166.5 L180.3,169.8 L183.0,172.9 L185.7,176.0 L188.3,179.0 L191.0,181.8 L193.7,184.6 L196.3,187.3 L199.0,189.9 L201.7,192.5 L204.3,194.9 L207.0,197.2 L209.7,199.5 L212.3,201.6 L215.0,203.7 L217.7,205.7 L220.3,207.7 L223.0,209.5 L225.7,211.3 L228.3,212.9 L231.0,214.6 L233.7,216.1 L236.3,217.6 L239.0,218.9 L241.7,220.3 L244.3,221.5 L247.0,222.7 L249.7,223.8 L252.3,224.9 L255.0,225.9 L257.7,226.8 L260.3,227.7 L263.0,228.5 L265.7,229.3 L268.3,230.0 L271.0,230.0 L273.7,230.0 L276.3,230.0 L279.0,230.0 L281.7,230.0 L284.3,230.0 L287.0,230.0 L289.7,230.0 L292.3,230.0 L295.0,230.0 L297.7,230.0 L300.3,230.0 L303.0,230.0 L305.7,230.0 L308.3,230.0 L311.0,230.0 L313.7,230.0 L316.3,230.0 L319.0,230.0 L321.7,230.0 L324.3,230.0 L327.0,230.0 L329.7,230.0 L332.3,230.0 L335.0,230.0 L337.7,230.0 L340.3,230.0 L343.0,230.0 L345.7,230.0 L348.3,230.0 L351.0,230.0 L353.7,230.0 L356.3,230.0 L359.0,230.0 L361.7,230.0 L364.3,230.0 L367.0,230.0 L369.7,230.0 L372.3,230.0 L375.0,230.0"/>
<path class="ln dash" d="M150,58H176"/>
<text x="182" y="62" class="s">softplus(m − Δ_c)</text>
<path class="la" d="M150,78H176"/>
<text x="182" y="82" class="s ac">w_c · softplus(m − Δ_c)</text>
<path class="lo dash" d="M268.3,230V104"/>
<text x="268.333" y="98" text-anchor="middle" class="s ok">m = 2</text>
<text x="276.333" y="130" class="s ok">w_c = 0:</text>
<text x="276.333" y="146" class="s ok">loss off</text>
<circle class="fa" cx="215.0" cy="177.5" r="3"/>
<circle class="fa" cx="215.0" cy="203.7" r="3"/>
<text x="221" y="171.47" class="s m">1.31</text>
<text x="207" y="207.735" text-anchor="end" class="s ac">0.66</text>
<text x="108.333" y="190" text-anchor="middle" class="s m">w_c = 1</text>
<text x="62" y="36" class="s m">loss for one chosen token</text>
</svg>
<figcaption>With m = 2 the weight w_c halves the loss at Δ = 1 and switches it off once the chosen token leads by 2 logits.</figcaption>
</figure>

- Target regularization: ℒ_target = (1/|T|) Σ_{j∈T} max(|y[j] - y_ref[j]| - τ_target, 0)², "where T = C ∪ {r} contains all target tokens."
- Non-target regularization: ℒ_nontarget = (1/|N|) Σ_{j∈N} (y[j] - y_ref[j])², "where N represents all non-target tokens."

<figure class="dg">
<svg viewBox="0 0 400 298" role="img" aria-label="Penalty against the logit drift d from the reference. Non-target tokens pay d squared from the first step, 4.0 at d equals 2. Target tokens pay nothing inside plus or minus 0.5 and only 2.25 at d equals 2."><title>Penalty against the logit drift d from the reference. Non-target tokens pay d squared from the first step, 4.0 at d equals 2. Target tokens pay nothing inside plus or minus 0.5 and only 2.25 at d equals 2.</title><desc>Target logits may drift 0.5 for free and pay less after that; every other logit pays for any drift.</desc>
<defs><marker id="d175c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="165" y="90" width="70" height="160" rx="0"/>
<text x="200" y="84" text-anchor="middle" class="s ok">free zone |d| ≤ τ = 0.5</text>
<path class="ln" d="M56,250H352" marker-end="url(#d175c1)"/>
<path class="ln" d="M60,250V80" marker-end="url(#d175c1)"/>
<path class="ln" d="M60,250V254"/>
<text x="60" y="267" text-anchor="middle" class="s m">−2</text>
<path class="ln" d="M130,250V254"/>
<text x="130" y="267" text-anchor="middle" class="s m">−1</text>
<path class="ln" d="M200,250V254"/>
<text x="200" y="267" text-anchor="middle" class="s m">0</text>
<path class="ln" d="M270,250V254"/>
<text x="270" y="267" text-anchor="middle" class="s m">1</text>
<path class="ln" d="M340,250V254"/>
<text x="340" y="267" text-anchor="middle" class="s m">2</text>
<path class="ln" d="M56,250H60"/>
<text x="51" y="254" text-anchor="end" class="s m">0</text>
<path class="ln" d="M56,210H60"/>
<text x="51" y="214" text-anchor="end" class="s m">1</text>
<path class="ln" d="M56,170H60"/>
<text x="51" y="174" text-anchor="end" class="s m">2</text>
<path class="ln" d="M56,130H60"/>
<text x="51" y="134" text-anchor="end" class="s m">3</text>
<path class="ln" d="M56,90H60"/>
<text x="51" y="94" text-anchor="end" class="s m">4</text>
<text x="200" y="288" text-anchor="middle" class="s">d = y[j] − y_ref[j]</text>
<path class="ln" d="M60.0,90.0 L61.4,93.2 L62.8,96.3 L64.2,99.5 L65.6,102.5 L67.0,105.6 L68.4,108.6 L69.8,111.6 L71.2,114.6 L72.6,117.5 L74.0,120.4 L75.4,123.3 L76.8,126.1 L78.2,128.9 L79.6,131.7 L81.0,134.4 L82.4,137.1 L83.8,139.8 L85.2,142.4 L86.6,145.0 L88.0,147.6 L89.4,150.1 L90.8,152.7 L92.2,155.1 L93.6,157.6 L95.0,160.0 L96.4,162.4 L97.8,164.7 L99.2,167.1 L100.6,169.3 L102.0,171.6 L103.4,173.8 L104.8,176.0 L106.2,178.2 L107.6,180.3 L109.0,182.4 L110.4,184.5 L111.8,186.5 L113.2,188.5 L114.6,190.5 L116.0,192.4 L117.4,194.3 L118.8,196.2 L120.2,198.0 L121.6,199.8 L123.0,201.6 L124.4,203.3 L125.8,205.1 L127.2,206.7 L128.6,208.4 L130.0,210.0 L131.4,211.6 L132.8,213.1 L134.2,214.7 L135.6,216.1 L137.0,217.6 L138.4,219.0 L139.8,220.4 L141.2,221.8 L142.6,223.1 L144.0,224.4 L145.4,225.7 L146.8,226.9 L148.2,228.1 L149.6,229.3 L151.0,230.4 L152.4,231.5 L153.8,232.6 L155.2,233.6 L156.6,234.6 L158.0,235.6 L159.4,236.5 L160.8,237.5 L162.2,238.3 L163.6,239.2 L165.0,240.0 L166.4,240.8 L167.8,241.5 L169.2,242.3 L170.6,242.9 L172.0,243.6 L173.4,244.2 L174.8,244.8 L176.2,245.4 L177.6,245.9 L179.0,246.4 L180.4,246.9 L181.8,247.3 L183.2,247.7 L184.6,248.1 L186.0,248.4 L187.4,248.7 L188.8,249.0 L190.2,249.2 L191.6,249.4 L193.0,249.6 L194.4,249.7 L195.8,249.9 L197.2,249.9 L198.6,250.0 L200.0,250.0 L201.4,250.0 L202.8,249.9 L204.2,249.9 L205.6,249.7 L207.0,249.6 L208.4,249.4 L209.8,249.2 L211.2,249.0 L212.6,248.7 L214.0,248.4 L215.4,248.1 L216.8,247.7 L218.2,247.3 L219.6,246.9 L221.0,246.4 L222.4,245.9 L223.8,245.4 L225.2,244.8 L226.6,244.2 L228.0,243.6 L229.4,242.9 L230.8,242.3 L232.2,241.5 L233.6,240.8 L235.0,240.0 L236.4,239.2 L237.8,238.3 L239.2,237.5 L240.6,236.5 L242.0,235.6 L243.4,234.6 L244.8,233.6 L246.2,232.6 L247.6,231.5 L249.0,230.4 L250.4,229.3 L251.8,228.1 L253.2,226.9 L254.6,225.7 L256.0,224.4 L257.4,223.1 L258.8,221.8 L260.2,220.4 L261.6,219.0 L263.0,217.6 L264.4,216.1 L265.8,214.7 L267.2,213.1 L268.6,211.6 L270.0,210.0 L271.4,208.4 L272.8,206.7 L274.2,205.1 L275.6,203.3 L277.0,201.6 L278.4,199.8 L279.8,198.0 L281.2,196.2 L282.6,194.3 L284.0,192.4 L285.4,190.5 L286.8,188.5 L288.2,186.5 L289.6,184.5 L291.0,182.4 L292.4,180.3 L293.8,178.2 L295.2,176.0 L296.6,173.8 L298.0,171.6 L299.4,169.3 L300.8,167.1 L302.2,164.7 L303.6,162.4 L305.0,160.0 L306.4,157.6 L307.8,155.1 L309.2,152.7 L310.6,150.1 L312.0,147.6 L313.4,145.0 L314.8,142.4 L316.2,139.8 L317.6,137.1 L319.0,134.4 L320.4,131.7 L321.8,128.9 L323.2,126.1 L324.6,123.3 L326.0,120.4 L327.4,117.5 L328.8,114.6 L330.2,111.6 L331.6,108.6 L333.0,105.6 L334.4,102.5 L335.8,99.5 L337.2,96.3 L338.6,93.2 L340.0,90.0"/>
<path class="la" d="M60.0,160.0 L61.4,162.4 L62.8,164.7 L64.2,167.1 L65.6,169.3 L67.0,171.6 L68.4,173.8 L69.8,176.0 L71.2,178.2 L72.6,180.3 L74.0,182.4 L75.4,184.5 L76.8,186.5 L78.2,188.5 L79.6,190.5 L81.0,192.4 L82.4,194.3 L83.8,196.2 L85.2,198.0 L86.6,199.8 L88.0,201.6 L89.4,203.3 L90.8,205.1 L92.2,206.7 L93.6,208.4 L95.0,210.0 L96.4,211.6 L97.8,213.1 L99.2,214.7 L100.6,216.1 L102.0,217.6 L103.4,219.0 L104.8,220.4 L106.2,221.8 L107.6,223.1 L109.0,224.4 L110.4,225.7 L111.8,226.9 L113.2,228.1 L114.6,229.3 L116.0,230.4 L117.4,231.5 L118.8,232.6 L120.2,233.6 L121.6,234.6 L123.0,235.6 L124.4,236.5 L125.8,237.5 L127.2,238.3 L128.6,239.2 L130.0,240.0 L131.4,240.8 L132.8,241.5 L134.2,242.3 L135.6,242.9 L137.0,243.6 L138.4,244.2 L139.8,244.8 L141.2,245.4 L142.6,245.9 L144.0,246.4 L145.4,246.9 L146.8,247.3 L148.2,247.7 L149.6,248.1 L151.0,248.4 L152.4,248.7 L153.8,249.0 L155.2,249.2 L156.6,249.4 L158.0,249.6 L159.4,249.7 L160.8,249.9 L162.2,249.9 L163.6,250.0 L165.0,250.0 L166.4,250.0 L167.8,250.0 L169.2,250.0 L170.6,250.0 L172.0,250.0 L173.4,250.0 L174.8,250.0 L176.2,250.0 L177.6,250.0 L179.0,250.0 L180.4,250.0 L181.8,250.0 L183.2,250.0 L184.6,250.0 L186.0,250.0 L187.4,250.0 L188.8,250.0 L190.2,250.0 L191.6,250.0 L193.0,250.0 L194.4,250.0 L195.8,250.0 L197.2,250.0 L198.6,250.0 L200.0,250.0 L201.4,250.0 L202.8,250.0 L204.2,250.0 L205.6,250.0 L207.0,250.0 L208.4,250.0 L209.8,250.0 L211.2,250.0 L212.6,250.0 L214.0,250.0 L215.4,250.0 L216.8,250.0 L218.2,250.0 L219.6,250.0 L221.0,250.0 L222.4,250.0 L223.8,250.0 L225.2,250.0 L226.6,250.0 L228.0,250.0 L229.4,250.0 L230.8,250.0 L232.2,250.0 L233.6,250.0 L235.0,250.0 L236.4,250.0 L237.8,249.9 L239.2,249.9 L240.6,249.7 L242.0,249.6 L243.4,249.4 L244.8,249.2 L246.2,249.0 L247.6,248.7 L249.0,248.4 L250.4,248.1 L251.8,247.7 L253.2,247.3 L254.6,246.9 L256.0,246.4 L257.4,245.9 L258.8,245.4 L260.2,244.8 L261.6,244.2 L263.0,243.6 L264.4,242.9 L265.8,242.3 L267.2,241.5 L268.6,240.8 L270.0,240.0 L271.4,239.2 L272.8,238.3 L274.2,237.5 L275.6,236.5 L277.0,235.6 L278.4,234.6 L279.8,233.6 L281.2,232.6 L282.6,231.5 L284.0,230.4 L285.4,229.3 L286.8,228.1 L288.2,226.9 L289.6,225.7 L291.0,224.4 L292.4,223.1 L293.8,221.8 L295.2,220.4 L296.6,219.0 L298.0,217.6 L299.4,216.1 L300.8,214.7 L302.2,213.1 L303.6,211.6 L305.0,210.0 L306.4,208.4 L307.8,206.7 L309.2,205.1 L310.6,203.3 L312.0,201.6 L313.4,199.8 L314.8,198.0 L316.2,196.2 L317.6,194.3 L319.0,192.4 L320.4,190.5 L321.8,188.5 L323.2,186.5 L324.6,184.5 L326.0,182.4 L327.4,180.3 L328.8,178.2 L330.2,176.0 L331.6,173.8 L333.0,171.6 L334.4,169.3 L335.8,167.1 L337.2,164.7 L338.6,162.4 L340.0,160.0"/>
<text x="346" y="94" class="s m">4.0</text>
<text x="346" y="164" class="s ac">2.25</text>
<path class="ln" d="M20,22H44"/>
<text x="50" y="26" class="s">N (non-target): d², × λ 0.4</text>
<path class="la" d="M20,46H44"/>
<text x="50" y="50" class="s ac">T (target): max(|d| − τ, 0)², × λ 0.05</text>
</svg>
<figcaption>Target logits may drift 0.5 for free and pay less after that; every other logit pays for any drift.</figcaption>
</figure>

- Total: ℒ_FTPO = ℒ_pref + λ_target ℒ_target + λ_nontarget ℒ_nontarget.
- "Logit-space operation... By using MSE loss on logits instead, we avoid this collateral pressure, localizing updates to just the logits we care about, i.e. the chosen & rejected."
- "Margin-based deactivation... The weight w_c automatically reduces to zero when chosen tokens win by margin m, preventing overtraining."
- "Two-part regularization: The two-part MSE loss allows target logits to move relatively freely, while constraining the remaining vocabulary to the reference."
- Results: "FTPO maintains quality within 1% of the baseline performance of gemma-3-12b, while achieving 83-92% suppression rates" and "FTPO achieves 90% suppression with <1% quality loss, while DPO achieves 80% with 15% quality degradation."

### Source 2: auto-antislop — implementation and hyperparameters (GitHub)
**URL:** https://github.com/sam-paech/auto-antislop
- "FTPO (Final-Token Preference Optimisation) is a preference optimisation training algorithm that constrains gradient updates to just a rejected/chosen continuation token."
- "Preference term: For each example the trainer computes Δ = logit(chosen) - logit(rejected) for all chosen+rejected pairs. In a given sample there is 1 rejected and typically 4+ chosen tokens. The loss is a function of the amount that all the chosen logits are beating the rejected, averaged across chosen tokens for that sample."
- "Two-part MSE regulariser: * lambda_mse * mse_non_target + * lambda_mse_target * mse_target. Where 'target' refers to the chosen & rejected logits for a given training example, and non-target refers to the remaining vocab."
- "We use MSE loss in logit space rather than KL loss, because applying softmax as part of the loss function (like KL does) creates learning pressure on the whole vocab, when we are instead trying to apply minimal, targeted gradient updates."
- "mse_target: This term applies tokenwise loss pressure on just the target tokens (rejected & chosen) to keep them close to the original weights."
- "tau: There is also a tau parameter for each of the two target loss terms, which acts as penalty free range (in logits) within which logits can move relative to baseline without incurring loss."
- Hyperparameters: `ftpo_beta: 0.1` (Global scale on pref loss); `ftpo_lambda_mse_target_tokenwise: 0.05`; `ftpo_tau_mse_target_tokenwise: 0.5`; `ftpo_lambda_mse: 0.4`; `ftpo_clip_epsilon_logits: 2` ("after winning vs rejected token by this margin, preference loss turns off").

### Source 3: PyImageSearch — Gradient Descent with Python
**URL:** https://pyimagesearch.com/2016/10/10/gradient-descent-with-python/
- "The gradient descent method is an iterative optimization algorithm that operates over a loss landscape (also called an optimization surface)."
- "The surface of our bowl is the loss landscape, which is a plot of the loss function."
- Update rule: "W += -alpha * gradient... The learning rate controls the size of our step."
- Seed: "W = np.random.randn(X.shape[1], 1); losses = []".
- Loop: "error = preds - trainY; loss = np.sum(error ** 2); losses.append(loss)".
- Plot: "plt.style.use('ggplot'); plt.figure(); plt.plot(np.arange(0, args['epochs']), losses); plt.title('Training Loss'); plt.xlabel('Epoch #'); plt.ylabel('Loss'); plt.show()".
- "This plot validates that our weight matrix is being updated in a manner that allows the classifier to learn from the training data. We can see the classification report for our dataset below... both classes are correctly classified 100% of the time."
- "Loss starts very high but rapidly drops to nearly zero."

<figure class="dg">
<svg viewBox="0 0 400 360" role="img" aria-label="The test loop: start an empty losses list, each epoch compute the FTPO loss and append it, then plot losses against np.arange of the epochs. The sketched curve starts high and drops toward zero."><title>The test loop: start an empty losses list, each epoch compute the FTPO loss and append it, then plot losses against np.arange of the epochs. The sketched curve starts high and drops toward zero.</title><desc>The test is the PyImageSearch pattern: one loss value per epoch goes into a list, and one plt.plot call draws it (curve shape is a sketch).</desc>
<defs><marker id="d175d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d175d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="70" y="10" width="240" height="26" rx="4"/>
<text x="190" y="28" text-anchor="middle" class="s mono">losses = []</text>
<path class="ln" d="M190,36V52" marker-end="url(#d175d1)"/>
<rect class="bxa" x="60" y="54" width="260" height="62" rx="4"/>
<text x="72" y="72" class="s mono">for epoch in range(epochs):</text>
<text x="101" y="89" class="s mono">loss = ftpo_loss(...)</text>
<text x="101" y="106" class="s mono">losses.append(loss)</text>
<path class="la" d="M320,100H340V68H324" marker-end="url(#d175d2)"/>
<text x="346" y="88" class="s ac">repeat</text>
<path class="ln" d="M190,116V132" marker-end="url(#d175d1)"/>
<rect class="bxo" x="52" y="134" width="296" height="26" rx="4"/>
<text x="200" y="152" text-anchor="middle" class="s mono">plt.plot(np.arange(0, epochs), losses)</text>
<path class="ln" d="M200,160V176" marker-end="url(#d175d1)"/>
<text x="220" y="194" text-anchor="middle" class="s">Training Loss</text>
<path class="ln" d="M70,330H376" marker-end="url(#d175d1)"/>
<path class="ln" d="M70,330V190" marker-end="url(#d175d1)"/>
<path class="la" d="M74.0,210.0 L78.8,221.0 L83.7,231.0 L88.5,240.1 L93.3,248.2 L98.2,255.6 L103.0,262.3 L107.8,268.4 L112.7,273.9 L117.5,278.8 L122.3,283.3 L127.2,287.4 L132.0,291.1 L136.8,294.4 L141.7,297.4 L146.5,300.1 L151.3,302.6 L156.2,304.8 L161.0,306.8 L165.8,308.7 L170.7,310.3 L175.5,311.8 L180.3,313.1 L185.2,314.4 L190.0,315.5 L194.8,316.5 L199.7,317.4 L204.5,318.2 L209.3,318.9 L214.2,319.6 L219.0,320.2 L223.8,320.8 L228.7,321.3 L233.5,321.7 L238.3,322.1 L243.2,322.5 L248.0,322.8 L252.8,323.1 L257.7,323.4 L262.5,323.7 L267.3,323.9 L272.2,324.1 L277.0,324.3 L281.8,324.4 L286.7,324.6 L291.5,324.7 L296.3,324.8 L301.2,324.9 L306.0,325.0 L310.8,325.1 L315.7,325.2 L320.5,325.3 L325.3,325.4 L330.2,325.4 L335.0,325.5 L339.8,325.5 L344.7,325.6 L349.5,325.6 L354.3,325.6 L359.2,325.7 L364.0,325.7"/>
<text x="220" y="350" text-anchor="middle" class="s">Epoch #</text>
<text x="62" y="270" text-anchor="end" class="s">Loss</text>
<text x="90" y="214" class="s m">starts high</text>
<text x="250" y="300" text-anchor="middle" class="s m">drops near zero</text>
</svg>
<figcaption>The test is the PyImageSearch pattern: one loss value per epoch goes into a list, and one plt.plot call draws it (curve shape is a sketch).</figcaption>
</figure>

## The single fact

**The FTPO loss is a three-term function — preference loss with margin (logit gaps pushed beyond m), target MSE regularization (allowed to drift inside a τ grace bandwidth), and non-target MSE regularization (anchored to reference) — and to test that it computes and plots correctly, you iterate the loss computation, append each value to a list, and render it with plt.plot(np.arange(0, args['epochs']), losses) — the same one-line pattern PyImageSearch uses for any gradient-descent curve, replacing only the loss formula.**

## What is still missing

- The actual run of the plot (this report is source-backed, not a code-execution record): a full test would execute `python` to compute the FTPO loss over N iterations and render the PNG; the apparatus for that is confirmed by PyImageSearch, and the formula is confirmed by the paper.
- The FTPO loss figure in Appendix J of the arxiv paper was not fully retrieved; the paper's plotted figure of the loss surface is referenced but its exact geometry is not.
- A runnable comparison plot of FTPO vs DPO loss curves over training epochs (the paper shows results; the code in the repo trains and logs them, but the comparison illustration belongs to the repo's outputs, not to my three sources).

## Next targets

- Item 177: the next chapter in the tree after the Python & Scientific Computing block.
