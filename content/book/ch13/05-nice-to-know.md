# Nice to Know

## Idea
A tour of advanced Bayesian and probabilistic ideas: uncertainty in deep networks, Expectation Propagation, causal inference, nonparametric models, information geometry, PAC-Bayes bounds, and conformal prediction.

## Picture
```mermaid
flowchart TD
    accTitle: Nice to Know
    accDescr: Flowchart: Nice to know; Bayesian deep learning MC Dropout, Bayes by Backprop, Laplace; Expectation Propagation mass-covering KL(p || q); Causal inference do-operator, ...
  R["Nice to know"] --> B["Bayesian deep learning<br/>MC Dropout, Bayes by Backprop, Laplace"]
  R --> EP["Expectation Propagation<br/>mass-covering KL(p || q)"]
  R --> C["Causal inference<br/>do-operator, counterfactuals, IVs"]
  R --> N["Bayesian nonparametrics<br/>Dirichlet Process, Indian Buffet"]
  R --> IG["Information geometry<br/>Fisher metric, natural gradient"]
  R --> PB["PAC-Bayes bounds<br/>KL(Q || P) as complexity"]
  R --> CP["Conformal prediction<br/>distribution-free coverage"]
```

Collection of advanced Bayesian and probabilistic concepts at edge of mainstream ML practice. Some — like Bayesian deep learning and conformal prediction — now show up in production systems. Others — like information geometry and PAC-Bayes bounds — mostly live in research papers but shape how we think about learning. Senior practitioner should recognize all of them.

## Bayesian Deep Learning

Uncomfortable truth about standard neural networks: give number with no signal whether number is trustworthy. Ask classifier trained on cats and dogs about toaster, it confidently says “dog, 92%.” No mechanism to say “I have absolutely no idea what this is.”

Imagine building diagnostic model for small rural clinic. Model reads chest X-rays and flags potential tuberculosis cases. Trained on data from large urban hospitals. When patient arrives with unusual presentation model never saw, you do not want confident wrong answer. You want model to raise hand and say “this one needs a human.” Promise of Bayesian deep learning: neural networks that carry uncertainty through every prediction.

Core idea: learn **distribution** over weights instead of single fixed value. Average predictions across plausible weight configurations. Prediction spread shows confidence.

Core challenge: ResNet-50 has about 25 million weights. Full probability distribution over each weight is astronomically expensive. Nobody does that in practice. People use clever approximations. Three became field workhorses.

### MC Dropout

Back to clinic. You already trained standard network with dropout — technique where random neurons zero out during training to prevent overfitting. Normally dropout turns off at test time. MC Dropout says: don’t.

Keep dropout on. Run same X-ray through network 50 times. Each forward pass drops different neurons, so you get 50 slightly different predictions. If all 50 agree — “tuberculosis, tuberculosis, tuberculosis” — model confident. If scattered — “tuberculosis, pneumonia, normal, tuberculosis, normal” — model uncertain. Mean of 50 predictions is estimate. Standard deviation is uncertainty.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="MC Dropout: the same X-ray goes through the network many times, each time with different neurons dropped, giving slightly different outputs. If 50 outputs cluster, the model is confident; if they scatter, it is unsure. 50 passes at 0.04 seconds each take 2 seconds."><title>MC Dropout: the same X-ray goes through the network many times, each time with different neurons dropped, giving slightly different outputs. If 50 outputs cluster, the model is confident; if they scatter, it is unsure. 50 passes at 0.04 seconds each take 2 seconds.</title><desc>Dropout stays on, so each pass uses a different thinned network; the spread of the 50 answers is the uncertainty.</desc>
<defs><marker id="b1305aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="96" width="76" height="40" rx="5"/>
<text class="s" x="48" y="121" text-anchor="middle">X-ray</text>
<rect class="bx" x="120" y="16" width="150" height="60" rx="6"/>
<path class="gr" d="M155,30 L190,46"/>
<path class="gr" d="M155,30 L190,62"/>
<path class="gr" d="M155,46 L190,46"/>
<path class="gr" d="M155,46 L190,62"/>
<path class="gr" d="M155,62 L190,46"/>
<path class="gr" d="M155,62 L190,62"/>
<path class="gr" d="M200,46 L235,30"/>
<path class="gr" d="M200,46 L235,46"/>
<path class="gr" d="M200,62 L235,30"/>
<path class="gr" d="M200,62 L235,46"/>
<circle class="bxa" cx="150" cy="30" r="5"/>
<circle class="bxa" cx="150" cy="46" r="5"/>
<circle class="bxa" cx="150" cy="62" r="5"/>
<circle class="bxw dash" cx="195" cy="30" r="5"/>
<circle class="bxa" cx="195" cy="46" r="5"/>
<circle class="bxa" cx="195" cy="62" r="5"/>
<circle class="bxa" cx="240" cy="30" r="5"/>
<circle class="bxa" cx="240" cy="46" r="5"/>
<circle class="bxw dash" cx="240" cy="62" r="5"/>
<path class="ln" d="M86,116 L118,46" marker-end="url(#b1305aa)"/>
<path class="ln" d="M270,46 H296" marker-end="url(#b1305aa)"/>
<text class="s mono" x="302" y="51">pass 1: TB 0.91</text>
<rect class="bx" x="120" y="86" width="150" height="60" rx="6"/>
<path class="gr" d="M155,100 L190,100"/>
<path class="gr" d="M155,100 L190,132"/>
<path class="gr" d="M155,116 L190,100"/>
<path class="gr" d="M155,116 L190,132"/>
<path class="gr" d="M155,132 L190,100"/>
<path class="gr" d="M155,132 L190,132"/>
<path class="gr" d="M200,100 L235,116"/>
<path class="gr" d="M200,100 L235,132"/>
<path class="gr" d="M200,132 L235,116"/>
<path class="gr" d="M200,132 L235,132"/>
<circle class="bxa" cx="150" cy="100" r="5"/>
<circle class="bxa" cx="150" cy="116" r="5"/>
<circle class="bxa" cx="150" cy="132" r="5"/>
<circle class="bxa" cx="195" cy="100" r="5"/>
<circle class="bxw dash" cx="195" cy="116" r="5"/>
<circle class="bxa" cx="195" cy="132" r="5"/>
<circle class="bxw dash" cx="240" cy="100" r="5"/>
<circle class="bxa" cx="240" cy="116" r="5"/>
<circle class="bxa" cx="240" cy="132" r="5"/>
<path class="ln" d="M86,116 L118,116" marker-end="url(#b1305aa)"/>
<path class="ln" d="M270,116 H296" marker-end="url(#b1305aa)"/>
<text class="s mono" x="302" y="121">pass 2: TB 0.88</text>
<rect class="bx" x="120" y="156" width="150" height="60" rx="6"/>
<path class="gr" d="M155,170 L190,170"/>
<path class="gr" d="M155,170 L190,186"/>
<path class="gr" d="M155,186 L190,170"/>
<path class="gr" d="M155,186 L190,186"/>
<path class="gr" d="M155,202 L190,170"/>
<path class="gr" d="M155,202 L190,186"/>
<path class="gr" d="M200,170 L235,170"/>
<path class="gr" d="M200,170 L235,202"/>
<path class="gr" d="M200,186 L235,170"/>
<path class="gr" d="M200,186 L235,202"/>
<circle class="bxa" cx="150" cy="170" r="5"/>
<circle class="bxa" cx="150" cy="186" r="5"/>
<circle class="bxa" cx="150" cy="202" r="5"/>
<circle class="bxa" cx="195" cy="170" r="5"/>
<circle class="bxa" cx="195" cy="186" r="5"/>
<circle class="bxw dash" cx="195" cy="202" r="5"/>
<circle class="bxa" cx="240" cy="170" r="5"/>
<circle class="bxw dash" cx="240" cy="186" r="5"/>
<circle class="bxa" cx="240" cy="202" r="5"/>
<path class="ln" d="M86,116 L118,186" marker-end="url(#b1305aa)"/>
<path class="ln" d="M270,186 H296" marker-end="url(#b1305aa)"/>
<text class="s mono" x="302" y="191">pass 3: TB 0.93</text>
<text class="s m" x="195" y="232" text-anchor="middle">… 50 passes, 0.04 s each = 2 s</text>
<text class="s ok" x="10" y="280">agree</text>
<text class="s m" x="70" y="280">confident</text>
<path class="gr" d="M160,276 H450"/>
<circle class="fo" cx="441.342" cy="276" r="3"/>
<circle class="fo" cx="415.233" cy="276" r="3"/>
<circle class="fo" cx="424.435" cy="276" r="3"/>
<circle class="fo" cx="422.275" cy="276" r="3"/>
<circle class="fo" cx="428.266" cy="276" r="3"/>
<circle class="fo" cx="408.802" cy="276" r="3"/>
<circle class="fo" cx="417.391" cy="276" r="3"/>
<circle class="fo" cx="414.462" cy="276" r="3"/>
<circle class="fo" cx="411.651" cy="276" r="3"/>
<circle class="fo" cx="413.659" cy="276" r="3"/>
<circle class="fo" cx="416.542" cy="276" r="3"/>
<circle class="fo" cx="418.505" cy="276" r="3"/>
<circle class="fo" cx="413.112" cy="276" r="3"/>
<circle class="fo" cx="424.672" cy="276" r="3"/>
<circle class="fo" cx="416.237" cy="276" r="3"/>
<circle class="fo" cx="393.179" cy="276" r="3"/>
<circle class="fo" cx="431.359" cy="276" r="3"/>
<circle class="fo" cx="417.591" cy="276" r="3"/>
<circle class="fo" cx="414.533" cy="276" r="3"/>
<circle class="fo" cx="423.335" cy="276" r="3"/>
<text class="s wa" x="10" y="324">scatter</text>
<text class="s m" x="70" y="324">unsure</text>
<path class="gr" d="M160,320 H450"/>
<circle class="fw" cx="183.876" cy="320" r="3"/>
<circle class="fw" cx="181.663" cy="320" r="3"/>
<circle class="fw" cx="295.837" cy="320" r="3"/>
<circle class="fw" cx="257.619" cy="320" r="3"/>
<circle class="fw" cx="273.684" cy="320" r="3"/>
<circle class="fw" cx="407.257" cy="320" r="3"/>
<circle class="fw" cx="311.721" cy="320" r="3"/>
<circle class="fw" cx="320.793" cy="320" r="3"/>
<circle class="fw" cx="236.128" cy="320" r="3"/>
<circle class="fw" cx="180.727" cy="320" r="3"/>
<circle class="fw" cx="259.362" cy="320" r="3"/>
<circle class="fw" cx="210.178" cy="320" r="3"/>
<circle class="fw" cx="307.668" cy="320" r="3"/>
<circle class="fw" cx="435.156" cy="320" r="3"/>
<circle class="fw" cx="350.539" cy="320" r="3"/>
<circle class="fw" cx="221.961" cy="320" r="3"/>
<circle class="fw" cx="407.722" cy="320" r="3"/>
<circle class="fw" cx="382.454" cy="320" r="3"/>
<circle class="fw" cx="366.179" cy="320" r="3"/>
<circle class="fw" cx="411.121" cy="320" r="3"/>
<path class="ln" d="M160,358 H450"/>
<text class="s m" x="160" y="374" text-anchor="middle">0</text>
<text class="s m" x="305" y="374" text-anchor="middle">0.5</text>
<text class="s m" x="450" y="374" text-anchor="middle">1</text>
<text class="s m" x="10" y="254">P(TB), 20 of the 50 passes:</text>
</svg>
<figcaption>Dropout stays on, so each pass uses a different thinned network; the spread of the 50 answers is the uncertainty.</figcaption>
</figure>

Gal and Ghahramani showed in 2016 this is mathematically equivalent to specific form of variational inference. Fancy way to say: not hack — theoretical justification exists for dropout-as-uncertainty. Prediction spread approximates proper Bayesian posterior, at least roughly.

Beauty of MC Dropout: nearly free. Dropout already in network. Forward pass already familiar. Only cost: run many times instead of once. For clinic, X-ray might take 2 seconds instead of 0.04 seconds. For life-or-death diagnosis, bargain.

Limitation: uncertainty quality depends heavily on dropout rate and placement. Too little dropout and every forward pass gives same answer — uncertainty estimate flatlines. Approximation also becomes overly confident on some out-of-distribution inputs. Good first step, not final word.

### Bayes by Backprop

If MC Dropout is “bolt it on after training” approach, Bayes by Backprop is “bake it in from start” approach. Blundell et al. (2015) replaced each fixed weight with Gaussian distribution parameterized by mean and standard deviation. During each forward pass, you *sample* concrete weight from that Gaussian using **reparameterization trick** — way to express random sampling so gradients can flow through it during backpropagation.

Loss function changes too. Instead of minimizing prediction error alone, minimize prediction error *plus* KL divergence term measuring how far learned weight distributions moved from prior, usually simple Gaussian. Variational inference applied directly to neural network weights.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: a normal network weight is one number, 0.8. Right: in Bayes by Backprop the weight is a Gaussian with learned mean mu and spread sigma; each pass samples w equals mu plus sigma times epsilon. The loss adds a KL term to the prior."><title>Left: a normal network weight is one number, 0.8. Right: in Bayes by Backprop the weight is a Gaussian with learned mean mu and spread sigma; each pass samples w equals mu plus sigma times epsilon. The loss adds a KL term to the prior.</title><desc>Each weight becomes a little bell curve with two learned numbers, μ and σ, and the loss pays for moving it away from the prior.</desc>
<text class="h" x="110" y="24" text-anchor="middle">normal weight</text>
<text class="h" x="350" y="24" text-anchor="middle">Bayes by Backprop</text>
<path class="ln" d="M20,170 H200"/>
<path class="la" d="M110,170 V60"/>
<circle class="fa" cx="110" cy="60" r="4"/>
<text class="s mono" x="110" y="190" text-anchor="middle">w = 0.8</text>
<text class="s m" x="110" y="210" text-anchor="middle">1 number</text>
<path class="gr" d="M230,12 V230"/>
<path class="ln" d="M250,170 H450"/>
<path class="la" d="M246.0,166.5 L248.1,166.0 L250.2,165.4 L252.2,164.8 L254.3,164.1 L256.4,163.3 L258.5,162.4 L260.6,161.5 L262.6,160.4 L264.7,159.3 L266.8,158.1 L268.9,156.7 L271.0,155.3 L273.0,153.7 L275.1,152.0 L277.2,150.2 L279.3,148.3 L281.4,146.2 L283.4,144.0 L285.5,141.7 L287.6,139.3 L289.7,136.7 L291.8,134.1 L293.8,131.3 L295.9,128.4 L298.0,125.4 L300.1,122.4 L302.2,119.3 L304.2,116.1 L306.3,112.9 L308.4,109.6 L310.5,106.3 L312.6,103.1 L314.6,99.8 L316.7,96.6 L318.8,93.5 L320.9,90.4 L323.0,87.5 L325.0,84.6 L327.1,81.9 L329.2,79.4 L331.3,77.0 L333.4,74.9 L335.4,72.9 L337.5,71.2 L339.6,69.7 L341.7,68.5 L343.8,67.5 L345.8,66.8 L347.9,66.4 L350.0,66.3 L352.1,66.4 L354.2,66.8 L356.2,67.5 L358.3,68.5 L360.4,69.7 L362.5,71.2 L364.6,72.9 L366.6,74.9 L368.7,77.0 L370.8,79.4 L372.9,81.9 L375.0,84.6 L377.0,87.5 L379.1,90.4 L381.2,93.5 L383.3,96.6 L385.4,99.8 L387.4,103.1 L389.5,106.3 L391.6,109.6 L393.7,112.9 L395.8,116.1 L397.8,119.3 L399.9,122.4 L402.0,125.4 L404.1,128.4 L406.2,131.3 L408.2,134.1 L410.3,136.7 L412.4,139.3 L414.5,141.7 L416.6,144.0 L418.6,146.2 L420.7,148.3 L422.8,150.2 L424.9,152.0 L427.0,153.7 L429.0,155.3 L431.1,156.7 L433.2,158.1 L435.3,159.3 L437.4,160.4 L439.4,161.5 L441.5,162.4 L443.6,163.3 L445.7,164.1 L447.8,164.8 L449.8,165.4 L451.9,166.0 L454.0,166.5"/>
<path class="ln dash" d="M350,170 V66.3"/>
<path class="lo" d="M350,107.1 H390"/>
<text class="s ok" x="370" y="101.088" text-anchor="middle">σ</text>
<text class="s mono ac" x="350" y="190" text-anchor="middle">μ</text>
<text class="s m" x="350" y="210" text-anchor="middle">2 numbers</text>
<circle class="fw" cx="378" cy="170" r="4"/>
<text class="s wa" x="386" y="162">sample</text>
<text class="s mono" x="20" y="252">each pass: w = μ + σ × ε,  ε ~ N(0,1)</text>
<text class="s mono ok" x="20" y="276">loss = error + KL(q(w) || prior)</text>
</svg>
<figcaption>Each weight becomes a little bell curve with two learned numbers, μ and σ, and the loss pays for moving it away from the prior.</figcaption>
</figure>

For clinic model, Bayes by Backprop gives richer, more principled uncertainty estimates than MC Dropout. Tradeoff is real: training takes roughly twice as long, you learn two parameters per weight instead of one, optimization landscape is harder, hyperparameters increase. In practice, most teams try MC Dropout first and move to Bayes by Backprop only when MC Dropout uncertainty is not good enough.

### Laplace Approximation

Laplace approximation is “I already trained network, can I add uncertainty without retraining?” answer. Answer: yes.

Idea: train network normal way, reach single weight set — MAP estimate, peak of posterior landscape. Now stand on peak and inspect terrain curvature around it. Sharp narrow peak means small weight changes swing loss hard — model sensitive, uncertainty low in steep directions. Flat terrain means predictions barely change when you move — model uncertain about those weight values.

Mathematically, fit Gaussian centered at trained weights. Shape comes from **Hessian** — matrix of second derivatives of loss at those weights. Hessian captures curvature. Large second derivative means sharp peak, low uncertainty. Small second derivative means flat peak, high uncertainty. Inverse Hessian becomes covariance matrix of Gaussian posterior approximation.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: a sharp peak at the trained weights gives a large second derivative and a narrow fitted Gaussian. Right: a flat peak gives a small second derivative and a wide Gaussian. The covariance is the inverse Hessian."><title>Left: a sharp peak at the trained weights gives a large second derivative and a narrow fitted Gaussian. Right: a flat peak gives a small second derivative and a wide Gaussian. The covariance is the inverse Hessian.</title><desc>Curvature at the trained weights sets the Gaussian: sharp peak, small spread; flat peak, big spread.</desc>
<text class="h" x="120" y="24" text-anchor="middle">sharp peak</text>
<path class="ln" d="M15,190 H225"/>
<path class="ln" d="M18.0,190.0 L19.3,190.0 L20.6,190.0 L21.8,190.0 L23.1,190.0 L24.4,190.0 L25.7,190.0 L26.9,190.0 L28.2,190.0 L29.5,190.0 L30.8,190.0 L32.0,190.0 L33.3,190.0 L34.6,190.0 L35.8,190.0 L37.1,190.0 L38.4,190.0 L39.7,190.0 L40.9,190.0 L42.2,190.0 L43.5,190.0 L44.8,190.0 L46.1,190.0 L47.3,190.0 L48.6,190.0 L49.9,190.0 L51.2,190.0 L52.4,190.0 L53.7,190.0 L55.0,190.0 L56.2,190.0 L57.5,190.0 L58.8,190.0 L60.1,189.9 L61.3,189.9 L62.6,189.9 L63.9,189.9 L65.2,189.8 L66.5,189.8 L67.7,189.7 L69.0,189.6 L70.3,189.4 L71.5,189.3 L72.8,189.1 L74.1,188.8 L75.4,188.4 L76.7,188.0 L77.9,187.5 L79.2,186.9 L80.5,186.1 L81.8,185.2 L83.0,184.1 L84.3,182.8 L85.6,181.2 L86.8,179.5 L88.1,177.4 L89.4,175.0 L90.7,172.4 L91.9,169.3 L93.2,166.0 L94.5,162.2 L95.8,158.1 L97.1,153.7 L98.3,148.8 L99.6,143.7 L100.9,138.2 L102.2,132.4 L103.4,126.4 L104.7,120.2 L106.0,114.0 L107.2,107.6 L108.5,101.3 L109.8,95.1 L111.1,89.2 L112.3,83.5 L113.6,78.2 L114.9,73.4 L116.2,69.3 L117.4,65.8 L118.7,63.0 L120.0,61.1 L121.3,60.2 L122.6,60.1 L123.8,61.0 L125.1,62.8 L126.4,65.5 L127.7,69.1 L128.9,73.5 L130.2,78.5 L131.5,84.2 L132.8,90.3 L134.0,96.7 L135.3,103.5 L136.6,110.3 L137.8,117.1 L139.1,123.8 L140.4,130.4 L141.7,136.7 L142.9,142.7 L144.2,148.3 L145.5,153.5 L146.8,158.3 L148.1,162.7 L149.3,166.6 L150.6,170.1 L151.9,173.2 L153.2,175.9 L154.4,178.3 L155.7,180.3 L157.0,182.0 L158.2,183.5 L159.5,184.7 L160.8,185.8 L162.1,186.6 L163.4,187.3 L164.6,187.9 L165.9,188.4 L167.2,188.7 L168.4,189.0 L169.7,189.2 L171.0,189.4 L172.3,189.6 L173.6,189.7 L174.8,189.8 L176.1,189.8 L177.4,189.9 L178.6,189.9 L179.9,189.9 L181.2,190.0 L182.5,190.0 L183.8,190.0 L185.0,190.0 L186.3,190.0 L187.6,190.0 L188.9,190.0 L190.1,190.0 L191.4,190.0 L192.7,190.0 L193.9,190.0 L195.2,190.0 L196.5,190.0 L197.8,190.0 L199.1,190.0 L200.3,190.0 L201.6,190.0 L202.9,190.0 L204.1,190.0 L205.4,190.0 L206.7,190.0 L208.0,190.0 L209.2,190.0 L210.5,190.0 L211.8,190.0 L213.1,190.0 L214.4,190.0 L215.6,190.0 L216.9,190.0 L218.2,190.0 L219.4,190.0 L220.7,190.0 L222.0,190.0"/>
<path class="la dash" d="M18.0,190.0 L19.3,190.0 L20.6,190.0 L21.8,190.0 L23.1,190.0 L24.4,190.0 L25.7,190.0 L26.9,190.0 L28.2,190.0 L29.5,190.0 L30.8,190.0 L32.0,190.0 L33.3,190.0 L34.6,190.0 L35.8,190.0 L37.1,190.0 L38.4,190.0 L39.7,190.0 L40.9,190.0 L42.2,190.0 L43.5,190.0 L44.8,190.0 L46.1,190.0 L47.3,190.0 L48.6,190.0 L49.9,190.0 L51.2,190.0 L52.4,190.0 L53.7,190.0 L55.0,190.0 L56.2,190.0 L57.5,190.0 L58.8,190.0 L60.1,190.0 L61.3,190.0 L62.6,190.0 L63.9,189.9 L65.2,189.9 L66.5,189.9 L67.7,189.8 L69.0,189.8 L70.3,189.7 L71.5,189.6 L72.8,189.4 L74.1,189.2 L75.4,189.0 L76.7,188.7 L77.9,188.3 L79.2,187.8 L80.5,187.2 L81.8,186.5 L83.0,185.6 L84.3,184.6 L85.6,183.3 L86.8,181.8 L88.1,180.0 L89.4,177.9 L90.7,175.5 L91.9,172.7 L93.2,169.5 L94.5,166.0 L95.8,162.0 L97.1,157.6 L98.3,152.8 L99.6,147.6 L100.9,142.0 L102.2,136.1 L103.4,129.8 L104.7,123.4 L106.0,116.7 L107.2,110.0 L108.5,103.3 L109.8,96.8 L111.1,90.4 L112.3,84.4 L113.6,78.9 L114.9,73.9 L116.2,69.5 L117.4,65.9 L118.7,63.1 L120.0,61.2 L121.3,60.2 L122.6,60.1 L123.8,61.0 L125.1,62.7 L126.4,65.4 L127.7,68.9 L128.9,73.2 L130.2,78.1 L131.5,83.6 L132.8,89.5 L134.0,95.8 L135.3,102.4 L136.6,109.0 L137.8,115.8 L139.1,122.4 L140.4,128.9 L141.7,135.2 L142.9,141.2 L144.2,146.8 L145.5,152.1 L146.8,156.9 L148.1,161.4 L149.3,165.4 L150.6,169.0 L151.9,172.2 L153.2,175.1 L154.4,177.5 L155.7,179.7 L157.0,181.5 L158.2,183.1 L159.5,184.4 L160.8,185.5 L162.1,186.4 L163.4,187.1 L164.6,187.7 L165.9,188.2 L167.2,188.6 L168.4,188.9 L169.7,189.2 L171.0,189.4 L172.3,189.5 L173.6,189.7 L174.8,189.7 L176.1,189.8 L177.4,189.9 L178.6,189.9 L179.9,189.9 L181.2,189.9 L182.5,190.0 L183.8,190.0 L185.0,190.0 L186.3,190.0 L187.6,190.0 L188.9,190.0 L190.1,190.0 L191.4,190.0 L192.7,190.0 L193.9,190.0 L195.2,190.0 L196.5,190.0 L197.8,190.0 L199.1,190.0 L200.3,190.0 L201.6,190.0 L202.9,190.0 L204.1,190.0 L205.4,190.0 L206.7,190.0 L208.0,190.0 L209.2,190.0 L210.5,190.0 L211.8,190.0 L213.1,190.0 L214.4,190.0 L215.6,190.0 L216.9,190.0 L218.2,190.0 L219.4,190.0 L220.7,190.0 L222.0,190.0"/>
<path class="ln" d="M122.0,190 v6"/>
<text class="s m" x="120" y="212" text-anchor="middle">w* (trained)</text>
<text class="s" x="120" y="238" text-anchor="middle">big curvature</text>
<text class="s ok" x="120" y="256" text-anchor="middle">low uncertainty</text>
<text class="h" x="360" y="24" text-anchor="middle">flat peak</text>
<path class="ln" d="M255,190 H465"/>
<path class="ln" d="M258.0,179.5 L259.3,178.9 L260.6,178.2 L261.8,177.5 L263.1,176.8 L264.4,176.1 L265.6,175.3 L266.9,174.5 L268.2,173.7 L269.5,172.9 L270.8,172.0 L272.0,171.1 L273.3,170.1 L274.6,169.1 L275.9,168.1 L277.1,167.0 L278.4,166.0 L279.7,164.8 L280.9,163.7 L282.2,162.5 L283.5,161.3 L284.8,160.0 L286.1,158.7 L287.3,157.4 L288.6,156.1 L289.9,154.7 L291.1,153.3 L292.4,151.8 L293.7,150.4 L295.0,148.9 L296.2,147.4 L297.5,145.8 L298.8,144.2 L300.1,142.7 L301.4,141.1 L302.6,139.4 L303.9,137.8 L305.2,136.1 L306.4,134.4 L307.7,132.8 L309.0,131.1 L310.3,129.4 L311.6,127.7 L312.8,125.9 L314.1,124.2 L315.4,122.5 L316.6,120.8 L317.9,119.1 L319.2,117.4 L320.5,115.7 L321.8,114.0 L323.0,112.3 L324.3,110.7 L325.6,109.0 L326.9,107.4 L328.1,105.8 L329.4,104.2 L330.7,102.6 L331.9,101.0 L333.2,99.5 L334.5,97.9 L335.8,96.4 L337.1,94.9 L338.3,93.4 L339.6,91.8 L340.9,90.3 L342.1,88.8 L343.4,87.3 L344.7,85.8 L346.0,84.2 L347.2,82.7 L348.5,81.1 L349.8,79.5 L351.1,77.9 L352.4,76.3 L353.6,74.7 L354.9,73.1 L356.2,71.5 L357.4,69.9 L358.7,68.4 L360.0,67.0 L361.3,65.7 L362.6,64.5 L363.8,63.4 L365.1,62.4 L366.4,61.6 L367.6,60.9 L368.9,60.4 L370.2,60.1 L371.5,60.0 L372.8,60.1 L374.0,60.3 L375.3,60.7 L376.6,61.2 L377.9,61.9 L379.1,62.8 L380.4,63.8 L381.7,64.9 L382.9,66.2 L384.2,67.5 L385.5,69.0 L386.8,70.6 L388.1,72.2 L389.3,74.0 L390.6,75.8 L391.9,77.7 L393.1,79.6 L394.4,81.6 L395.7,83.7 L397.0,85.8 L398.2,87.9 L399.5,90.1 L400.8,92.3 L402.1,94.5 L403.4,96.7 L404.6,99.0 L405.9,101.3 L407.2,103.5 L408.4,105.8 L409.7,108.1 L411.0,110.4 L412.3,112.7 L413.6,114.9 L414.8,117.2 L416.1,119.4 L417.4,121.6 L418.6,123.8 L419.9,126.0 L421.2,128.1 L422.5,130.2 L423.8,132.3 L425.0,134.4 L426.3,136.4 L427.6,138.4 L428.9,140.3 L430.1,142.2 L431.4,144.1 L432.7,145.9 L433.9,147.7 L435.2,149.4 L436.5,151.1 L437.8,152.8 L439.1,154.4 L440.3,155.9 L441.6,157.5 L442.9,158.9 L444.1,160.4 L445.4,161.7 L446.7,163.1 L448.0,164.4 L449.2,165.6 L450.5,166.8 L451.8,168.0 L453.1,169.1 L454.4,170.2 L455.6,171.2 L456.9,172.2 L458.2,173.1 L459.4,174.1 L460.7,174.9 L462.0,175.8"/>
<path class="la dash" d="M258.0,189.4 L259.3,189.3 L260.6,189.3 L261.8,189.2 L263.1,189.1 L264.4,188.9 L265.6,188.8 L266.9,188.7 L268.2,188.5 L269.5,188.3 L270.8,188.2 L272.0,187.9 L273.3,187.7 L274.6,187.5 L275.9,187.2 L277.1,186.9 L278.4,186.6 L279.7,186.2 L280.9,185.8 L282.2,185.4 L283.5,185.0 L284.8,184.5 L286.1,183.9 L287.3,183.4 L288.6,182.7 L289.9,182.1 L291.1,181.4 L292.4,180.6 L293.7,179.8 L295.0,178.9 L296.2,177.9 L297.5,176.9 L298.8,175.9 L300.1,174.8 L301.4,173.6 L302.6,172.3 L303.9,171.0 L305.2,169.5 L306.4,168.1 L307.7,166.5 L309.0,164.9 L310.3,163.1 L311.6,161.3 L312.8,159.5 L314.1,157.5 L315.4,155.5 L316.6,153.4 L317.9,151.2 L319.2,148.9 L320.5,146.6 L321.8,144.2 L323.0,141.7 L324.3,139.2 L325.6,136.6 L326.9,133.9 L328.1,131.2 L329.4,128.5 L330.7,125.7 L331.9,122.9 L333.2,120.0 L334.5,117.1 L335.8,114.3 L337.1,111.4 L338.3,108.4 L339.6,105.6 L340.9,102.7 L342.1,99.8 L343.4,97.0 L344.7,94.2 L346.0,91.5 L347.2,88.8 L348.5,86.2 L349.8,83.7 L351.1,81.3 L352.4,78.9 L353.6,76.7 L354.9,74.5 L356.2,72.5 L357.4,70.6 L358.7,68.9 L360.0,67.3 L361.3,65.8 L362.6,64.5 L363.8,63.4 L365.1,62.4 L366.4,61.6 L367.6,60.9 L368.9,60.4 L370.2,60.1 L371.5,60.0 L372.8,60.1 L374.0,60.3 L375.3,60.7 L376.6,61.2 L377.9,62.0 L379.1,62.9 L380.4,64.0 L381.7,65.2 L382.9,66.6 L384.2,68.2 L385.5,69.8 L386.8,71.7 L388.1,73.6 L389.3,75.7 L390.6,77.9 L391.9,80.2 L393.1,82.6 L394.4,85.1 L395.7,87.6 L397.0,90.3 L398.2,93.0 L399.5,95.7 L400.8,98.5 L402.1,101.4 L403.4,104.2 L404.6,107.1 L405.9,110.0 L407.2,112.9 L408.4,115.8 L409.7,118.7 L411.0,121.6 L412.3,124.4 L413.6,127.2 L414.8,130.0 L416.1,132.7 L417.4,135.4 L418.6,138.0 L419.9,140.6 L421.2,143.1 L422.5,145.5 L423.8,147.9 L425.0,150.2 L426.3,152.4 L427.6,154.5 L428.9,156.6 L430.1,158.6 L431.4,160.5 L432.7,162.3 L433.9,164.1 L435.2,165.8 L436.5,167.4 L437.8,168.9 L439.1,170.3 L440.3,171.7 L441.6,173.0 L442.9,174.2 L444.1,175.4 L445.4,176.5 L446.7,177.5 L448.0,178.5 L449.2,179.4 L450.5,180.2 L451.8,181.0 L453.1,181.7 L454.4,182.4 L455.6,183.1 L456.9,183.7 L458.2,184.2 L459.4,184.7 L460.7,185.2 L462.0,185.6"/>
<path class="ln" d="M371.8,190 v6"/>
<text class="s m" x="360" y="212" text-anchor="middle">w* (trained)</text>
<text class="s" x="360" y="238" text-anchor="middle">small curvature</text>
<text class="s wa" x="360" y="256" text-anchor="middle">high uncertainty</text>
<path class="gr" d="M240,12 V262"/>
<text class="s ac" x="240" y="290" text-anchor="middle">dashed: fitted Gaussian, covariance = H⁻¹</text>
</svg>
<figcaption>Curvature at the trained weights sets the Gaussian: sharp peak, small spread; flat peak, big spread.</figcaption>
</figure>

For 25-million-parameter network, full Hessian is impossible — 25-million-by-25-million matrix. People use approximations: **diagonal approximation** (treat weights as independent — fast, crude), **Kronecker-factored approximation** (KFAC — captures some same-layer correlations), or **low-rank approximation** (keep most important curvature directions).

Laplace approach shines in production when retraining is expensive. `laplace-torch` library for PyTorch makes it almost plug-and-play: train model, wrap in Laplace object, call `.fit()`, get uncertainty estimates. For clinic, we can take existing X-ray model, bolt on uncertainty, deploy without touching training pipeline.

Downside: works well only when posterior is approximately Gaussian near peak. If true posterior is multimodal — several distinct good weight configurations exist — Laplace approximation misses all but one. Like describing mountain range by shape of single summit. One dominant peak, great. Three similar peaks, story missing.

## Expectation Propagation

Previous sections used variational inference — workhorse of approximate Bayesian computation. VI finds simple distribution q close to true posterior p. Here “close” means minimizing KL(q || p), and that choice is **mode-seeking**. If true posterior has two humps and q can hold one, VI picks one hump and ignores other.

Think of odd-shaped puddle and circular tarp. KL(q || p) says: tarp must not extend beyond puddle. Result: tarp shrinks, covers one region perfectly, abandons rest. **Expectation Propagation** (EP), introduced by Tom Minka in 2001, flips divergence and minimizes KL(p || q), which is **mass-covering**. Now rule is: puddle must not extend beyond tarp. Tarp stretches to cover everything, even with loose fit.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Same two-hump posterior p on both sides. Left: VI with KL of q to p puts a narrow q on one hump. Right: EP with KL of p to q stretches a wide q over both humps."><title>Same two-hump posterior p on both sides. Left: VI with KL of q to p puts a narrow q on one hump. Right: EP with KL of p to q stretches a wide q over both humps.</title><desc>KL(q || p) makes q hide inside one hump; KL(p || q) makes q stretch to cover every hump.</desc>
<text class="h" x="120" y="24" text-anchor="middle">VI: KL(q || p)</text>
<path class="ln" d="M20,190 H220"/>
<path class="ln" d="M20.0,189.8 L21.2,189.8 L22.5,189.7 L23.8,189.7 L25.0,189.6 L26.2,189.4 L27.5,189.3 L28.8,189.1 L30.0,188.9 L31.2,188.6 L32.5,188.3 L33.8,187.9 L35.0,187.4 L36.2,186.8 L37.5,186.1 L38.8,185.3 L40.0,184.4 L41.2,183.4 L42.5,182.2 L43.8,180.8 L45.0,179.3 L46.2,177.6 L47.5,175.7 L48.8,173.6 L50.0,171.3 L51.2,168.8 L52.5,166.2 L53.8,163.4 L55.0,160.4 L56.2,157.3 L57.5,154.1 L58.8,150.9 L60.0,147.5 L61.2,144.2 L62.5,141.0 L63.8,137.8 L65.0,134.7 L66.2,131.9 L67.5,129.2 L68.8,126.8 L70.0,124.8 L71.2,123.0 L72.5,121.7 L73.8,120.7 L75.0,120.1 L76.2,120.0 L77.5,120.3 L78.8,121.0 L80.0,122.2 L81.2,123.7 L82.5,125.5 L83.8,127.7 L85.0,130.2 L86.2,133.0 L87.5,135.9 L88.8,139.0 L90.0,142.3 L91.2,145.6 L92.5,148.9 L93.8,152.2 L95.0,155.4 L96.2,158.6 L97.5,161.6 L98.8,164.5 L100.0,167.3 L101.2,169.8 L102.5,172.2 L103.8,174.4 L105.0,176.4 L106.2,178.2 L107.5,179.8 L108.8,181.2 L110.0,182.4 L111.2,183.5 L112.5,184.4 L113.8,185.2 L115.0,185.8 L116.2,186.2 L117.5,186.6 L118.8,186.7 L120.0,186.8 L121.2,186.7 L122.5,186.6 L123.8,186.2 L125.0,185.8 L126.2,185.2 L127.5,184.4 L128.8,183.5 L130.0,182.4 L131.2,181.2 L132.5,179.8 L133.8,178.2 L135.0,176.4 L136.2,174.4 L137.5,172.2 L138.8,169.8 L140.0,167.3 L141.2,164.5 L142.5,161.6 L143.8,158.6 L145.0,155.4 L146.2,152.2 L147.5,148.9 L148.8,145.6 L150.0,142.3 L151.2,139.0 L152.5,135.9 L153.8,133.0 L155.0,130.2 L156.2,127.7 L157.5,125.5 L158.8,123.7 L160.0,122.2 L161.2,121.0 L162.5,120.3 L163.8,120.0 L165.0,120.1 L166.2,120.7 L167.5,121.7 L168.8,123.0 L170.0,124.8 L171.2,126.8 L172.5,129.2 L173.8,131.9 L175.0,134.7 L176.2,137.8 L177.5,141.0 L178.8,144.2 L180.0,147.5 L181.2,150.9 L182.5,154.1 L183.8,157.3 L185.0,160.4 L186.2,163.4 L187.5,166.2 L188.8,168.8 L190.0,171.3 L191.2,173.6 L192.5,175.7 L193.8,177.6 L195.0,179.3 L196.2,180.8 L197.5,182.2 L198.8,183.4 L200.0,184.4 L201.2,185.3 L202.5,186.1 L203.8,186.8 L205.0,187.4 L206.2,187.9 L207.5,188.3 L208.8,188.6 L210.0,188.9 L211.2,189.1 L212.5,189.3 L213.8,189.4 L215.0,189.6 L216.2,189.7 L217.5,189.7 L218.8,189.8 L220.0,189.8"/>
<path class="la" d="M20.0,189.9 L21.2,189.8 L22.5,189.8 L23.8,189.7 L25.0,189.6 L26.2,189.5 L27.5,189.3 L28.8,189.1 L30.0,188.8 L31.2,188.4 L32.5,188.0 L33.8,187.5 L35.0,186.8 L36.2,186.0 L37.5,185.1 L38.8,183.9 L40.0,182.5 L41.2,180.9 L42.5,179.0 L43.8,176.8 L45.0,174.3 L46.2,171.4 L47.5,168.1 L48.8,164.5 L50.0,160.4 L51.2,155.9 L52.5,151.0 L53.8,145.7 L55.0,140.1 L56.2,134.1 L57.5,127.8 L58.8,121.3 L60.0,114.7 L61.2,108.0 L62.5,101.3 L63.8,94.7 L65.0,88.4 L66.2,82.3 L67.5,76.7 L68.8,71.7 L70.0,67.2 L71.2,63.5 L72.5,60.6 L73.8,58.5 L75.0,57.3 L76.2,57.0 L77.5,57.7 L78.8,59.2 L80.0,61.6 L81.2,64.9 L82.5,68.9 L83.8,73.6 L85.0,78.9 L86.2,84.7 L87.5,90.9 L88.8,97.3 L90.0,104.0 L91.2,110.7 L92.5,117.4 L93.8,124.0 L95.0,130.4 L96.2,136.5 L97.5,142.4 L98.8,147.9 L100.0,153.0 L101.2,157.7 L102.5,162.1 L103.8,166.0 L105.0,169.5 L106.2,172.6 L107.5,175.3 L108.8,177.7 L110.0,179.8 L111.2,181.6 L112.5,183.1 L113.8,184.4 L115.0,185.5 L116.2,186.4 L117.5,187.1 L118.8,187.7 L120.0,188.2 L121.2,188.6 L122.5,188.9 L123.8,189.2 L125.0,189.4 L126.2,189.5 L127.5,189.6 L128.8,189.7 L130.0,189.8 L131.2,189.8 L132.5,189.9 L133.8,189.9 L135.0,189.9 L136.2,190.0 L137.5,190.0 L138.8,190.0 L140.0,190.0 L141.2,190.0 L142.5,190.0 L143.8,190.0 L145.0,190.0 L146.2,190.0 L147.5,190.0 L148.8,190.0 L150.0,190.0 L151.2,190.0 L152.5,190.0 L153.8,190.0 L155.0,190.0 L156.2,190.0 L157.5,190.0 L158.8,190.0 L160.0,190.0 L161.2,190.0 L162.5,190.0 L163.8,190.0 L165.0,190.0 L166.2,190.0 L167.5,190.0 L168.8,190.0 L170.0,190.0 L171.2,190.0 L172.5,190.0 L173.8,190.0 L175.0,190.0 L176.2,190.0 L177.5,190.0 L178.8,190.0 L180.0,190.0 L181.2,190.0 L182.5,190.0 L183.8,190.0 L185.0,190.0 L186.2,190.0 L187.5,190.0 L188.8,190.0 L190.0,190.0 L191.2,190.0 L192.5,190.0 L193.8,190.0 L195.0,190.0 L196.2,190.0 L197.5,190.0 L198.8,190.0 L200.0,190.0 L201.2,190.0 L202.5,190.0 L203.8,190.0 L205.0,190.0 L206.2,190.0 L207.5,190.0 L208.8,190.0 L210.0,190.0 L211.2,190.0 L212.5,190.0 L213.8,190.0 L215.0,190.0 L216.2,190.0 L217.5,190.0 L218.8,190.0 L220.0,190.0"/>
<text class="s ac" x="120" y="214" text-anchor="middle">mode-seeking</text>
<text class="h" x="360" y="24" text-anchor="middle">EP: KL(p || q)</text>
<path class="ln" d="M260,190 H460"/>
<path class="ln" d="M260.0,189.8 L261.2,189.8 L262.5,189.7 L263.8,189.7 L265.0,189.6 L266.2,189.4 L267.5,189.3 L268.8,189.1 L270.0,188.9 L271.2,188.6 L272.5,188.3 L273.8,187.9 L275.0,187.4 L276.2,186.8 L277.5,186.1 L278.8,185.3 L280.0,184.4 L281.2,183.4 L282.5,182.2 L283.8,180.8 L285.0,179.3 L286.2,177.6 L287.5,175.7 L288.8,173.6 L290.0,171.3 L291.2,168.8 L292.5,166.2 L293.8,163.4 L295.0,160.4 L296.2,157.3 L297.5,154.1 L298.8,150.9 L300.0,147.5 L301.2,144.2 L302.5,141.0 L303.8,137.8 L305.0,134.7 L306.2,131.9 L307.5,129.2 L308.8,126.8 L310.0,124.8 L311.2,123.0 L312.5,121.7 L313.8,120.7 L315.0,120.1 L316.2,120.0 L317.5,120.3 L318.8,121.0 L320.0,122.2 L321.2,123.7 L322.5,125.5 L323.8,127.7 L325.0,130.2 L326.2,133.0 L327.5,135.9 L328.8,139.0 L330.0,142.3 L331.2,145.6 L332.5,148.9 L333.8,152.2 L335.0,155.4 L336.2,158.6 L337.5,161.6 L338.8,164.5 L340.0,167.3 L341.2,169.8 L342.5,172.2 L343.8,174.4 L345.0,176.4 L346.2,178.2 L347.5,179.8 L348.8,181.2 L350.0,182.4 L351.2,183.5 L352.5,184.4 L353.8,185.2 L355.0,185.8 L356.2,186.2 L357.5,186.6 L358.8,186.7 L360.0,186.8 L361.2,186.7 L362.5,186.6 L363.8,186.2 L365.0,185.8 L366.2,185.2 L367.5,184.4 L368.8,183.5 L370.0,182.4 L371.2,181.2 L372.5,179.8 L373.8,178.2 L375.0,176.4 L376.2,174.4 L377.5,172.2 L378.8,169.8 L380.0,167.3 L381.2,164.5 L382.5,161.6 L383.8,158.6 L385.0,155.4 L386.2,152.2 L387.5,148.9 L388.8,145.6 L390.0,142.3 L391.2,139.0 L392.5,135.9 L393.8,133.0 L395.0,130.2 L396.2,127.7 L397.5,125.5 L398.8,123.7 L400.0,122.2 L401.2,121.0 L402.5,120.3 L403.8,120.0 L405.0,120.1 L406.2,120.7 L407.5,121.7 L408.8,123.0 L410.0,124.8 L411.2,126.8 L412.5,129.2 L413.8,131.9 L415.0,134.7 L416.2,137.8 L417.5,141.0 L418.8,144.2 L420.0,147.5 L421.2,150.9 L422.5,154.1 L423.8,157.3 L425.0,160.4 L426.2,163.4 L427.5,166.2 L428.8,168.8 L430.0,171.3 L431.2,173.6 L432.5,175.7 L433.8,177.6 L435.0,179.3 L436.2,180.8 L437.5,182.2 L438.8,183.4 L440.0,184.4 L441.2,185.3 L442.5,186.1 L443.8,186.8 L445.0,187.4 L446.2,187.9 L447.5,188.3 L448.8,188.6 L450.0,188.9 L451.2,189.1 L452.5,189.3 L453.8,189.4 L455.0,189.6 L456.2,189.7 L457.5,189.7 L458.8,189.8 L460.0,189.8"/>
<path class="la" d="M260.0,182.0 L261.2,181.6 L262.5,181.2 L263.8,180.8 L265.0,180.3 L266.2,179.9 L267.5,179.4 L268.8,178.9 L270.0,178.4 L271.2,177.8 L272.5,177.3 L273.8,176.7 L275.0,176.1 L276.2,175.5 L277.5,174.9 L278.8,174.3 L280.0,173.7 L281.2,173.0 L282.5,172.3 L283.8,171.6 L285.0,170.9 L286.2,170.2 L287.5,169.4 L288.8,168.7 L290.0,167.9 L291.2,167.2 L292.5,166.4 L293.8,165.6 L295.0,164.7 L296.2,163.9 L297.5,163.1 L298.8,162.2 L300.0,161.4 L301.2,160.5 L302.5,159.6 L303.8,158.8 L305.0,157.9 L306.2,157.0 L307.5,156.1 L308.8,155.2 L310.0,154.3 L311.2,153.4 L312.5,152.6 L313.8,151.7 L315.0,150.8 L316.2,149.9 L317.5,149.0 L318.8,148.2 L320.0,147.3 L321.2,146.5 L322.5,145.6 L323.8,144.8 L325.0,144.0 L326.2,143.2 L327.5,142.4 L328.8,141.6 L330.0,140.9 L331.2,140.2 L332.5,139.5 L333.8,138.8 L335.0,138.1 L336.2,137.5 L337.5,136.9 L338.8,136.3 L340.0,135.7 L341.2,135.2 L342.5,134.7 L343.8,134.2 L345.0,133.8 L346.2,133.4 L347.5,133.0 L348.8,132.7 L350.0,132.4 L351.2,132.1 L352.5,131.9 L353.8,131.7 L355.0,131.5 L356.2,131.4 L357.5,131.3 L358.8,131.2 L360.0,131.2 L361.2,131.2 L362.5,131.3 L363.8,131.4 L365.0,131.5 L366.2,131.7 L367.5,131.9 L368.8,132.1 L370.0,132.4 L371.2,132.7 L372.5,133.0 L373.8,133.4 L375.0,133.8 L376.2,134.2 L377.5,134.7 L378.8,135.2 L380.0,135.7 L381.2,136.3 L382.5,136.9 L383.8,137.5 L385.0,138.1 L386.2,138.8 L387.5,139.5 L388.8,140.2 L390.0,140.9 L391.2,141.6 L392.5,142.4 L393.8,143.2 L395.0,144.0 L396.2,144.8 L397.5,145.6 L398.8,146.5 L400.0,147.3 L401.2,148.2 L402.5,149.0 L403.8,149.9 L405.0,150.8 L406.2,151.7 L407.5,152.6 L408.8,153.4 L410.0,154.3 L411.2,155.2 L412.5,156.1 L413.8,157.0 L415.0,157.9 L416.2,158.8 L417.5,159.6 L418.8,160.5 L420.0,161.4 L421.2,162.2 L422.5,163.1 L423.8,163.9 L425.0,164.7 L426.2,165.6 L427.5,166.4 L428.8,167.2 L430.0,167.9 L431.2,168.7 L432.5,169.4 L433.8,170.2 L435.0,170.9 L436.2,171.6 L437.5,172.3 L438.8,173.0 L440.0,173.7 L441.2,174.3 L442.5,174.9 L443.8,175.5 L445.0,176.1 L446.2,176.7 L447.5,177.3 L448.8,177.8 L450.0,178.4 L451.2,178.9 L452.5,179.4 L453.8,179.9 L455.0,180.3 L456.2,180.8 L457.5,181.2 L458.8,181.6 L460.0,182.0"/>
<text class="s ac" x="360" y="214" text-anchor="middle">mass-covering</text>
<text class="s m" x="120" y="240" text-anchor="middle">tarp inside puddle</text>
<text class="s m" x="360" y="240" text-anchor="middle">puddle inside tarp</text>
<path class="gr" d="M240,12 V250"/>
</svg>
<figcaption>KL(q || p) makes q hide inside one hump; KL(p || q) makes q stretch to cover every hump.</figcaption>
</figure>

EP breaks posterior into factors — one per data point or likelihood term — approximates each factor with simple distribution, then stitches factors back together. It iterates, refining one factor while others stay fixed. This message-passing structure fits models that factor into local terms, like Gaussian processes and graphical models.

EP powered sparse GP approximations in GPflow and sat at center of Microsoft’s Infer.NET framework. Less popular than VI or MCMC in day-to-day practice, partly because convergence is not guaranteed — iterations can oscillate. But when posterior has multiple modes and approximation must acknowledge all of them, reach for EP.

I underestimated EP for years and treated it like niche curiosity. Then I hit GP classification problem where VI uncertainty was dangerously overconfident, and EP gave much better calibrated answer. Moment of clarity: KL divergence direction is not mathematical detail. It is choice about what mistakes you accept.

## Causal Inference and Pearl’s Framework

Everything in ML so far has been about patterns in data. Correlations. Associations. “Patients who take drug X tend to recover faster.” But does drug X *cause* recovery? Or do healthier patients choose it? This question separates statistics from science. For decades, people treated it as unanswerable from observational data alone.

Judea Pearl, Turing Award computer scientist, built formal framework for rigorous causal reasoning. His key move: represent causal relationships as directed graphs — **causal diagrams** or **DAGs** (directed acyclic graphs) — where arrow from A to B means A directly causes B. Diagrams encode not what data shows, but what *we believe about world mechanics*.

Pearl organized causal reasoning into three rungs. **Association**: what patterns exist in data? Standard ML. **Intervention**: what happens if I *do* something? Realm of experiments. **Counterfactual**: what *would have* happened if things were different? Realm of individual-level “what-if” questions.

I still mix up rungs sometimes. Concrete example helps.

### The do-operator and do-calculus

Back to clinic. We observe patients who receive new drug recover at higher rates. In notation, P(recovery | drug) is high. But maybe sicker patients are less likely to get drug because doctor reserves it for mild cases. What we want is P(recovery | *do*(drug)) — probability of recovery if we *force* every patient to take drug, regardless of severity.

**do-operator**, written do(X = x), represents intervention: reach into system and set X to specific value, breaking arrows that normally point into X. Difference between *seeing* barometer drop, which predicts rain, and *smashing* barometer to low reading, which does not cause rain.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left, seeing: severity points to drug and to recovery, and drug points to recovery. Right, doing: do(drug) cuts the arrow from severity into drug; severity still points to recovery."><title>Left, seeing: severity points to drug and to recovery, and drug points to recovery. Right, doing: do(drug) cuts the arrow from severity into drug; severity still points to recovery.</title><desc>Seeing mixes in who chose the drug; doing sets the drug by hand, which cuts every arrow into it.</desc>
<defs><marker id="b1305ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1305eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="24" text-anchor="middle">seeing</text>
<rect class="bx" x="65" y="42" width="110" height="36" rx="5"/>
<text class="s" x="120" y="65" text-anchor="middle">severity</text>
<rect class="bxa" x="15" y="152" width="90" height="36" rx="5"/>
<text class="s" x="60" y="175" text-anchor="middle">drug</text>
<rect class="bxo" x="135" y="152" width="90" height="36" rx="5"/>
<text class="s" x="180" y="175" text-anchor="middle">recovery</text>
<path class="ln" d="M90,78 L64,150" marker-end="url(#b1305ea)"/>
<path class="ln" d="M150,78 L176,150" marker-end="url(#b1305ea)"/>
<path class="la" d="M105,170 H133" marker-end="url(#b1305eb)"/>
<text class="h" x="360" y="24" text-anchor="middle">doing</text>
<rect class="bx" x="305" y="42" width="110" height="36" rx="5"/>
<text class="s" x="360" y="65" text-anchor="middle">severity</text>
<rect class="bxa" x="255" y="152" width="90" height="36" rx="5"/>
<text class="s" x="300" y="175" text-anchor="middle">do(drug)</text>
<rect class="bxo" x="375" y="152" width="90" height="36" rx="5"/>
<text class="s" x="420" y="175" text-anchor="middle">recovery</text>
<path class="lw dash" d="M330,78 L304,150"/>
<text class="wa" x="306" y="118" text-anchor="middle">✕</text>
<path class="ln" d="M390,78 L416,150" marker-end="url(#b1305ea)"/>
<path class="la" d="M345,170 H373" marker-end="url(#b1305eb)"/>
<path class="gr" d="M240,12 V230"/>
<text class="s mono" x="120" y="216" text-anchor="middle">P(recovery | drug)</text>
<text class="s mono" x="360" y="216" text-anchor="middle">P(recovery | do(drug))</text>
<text class="s wa" x="120" y="236" text-anchor="middle">mixes in severity</text>
<text class="s ok" x="360" y="236" text-anchor="middle">effect of the drug</text>
<text class="s m" x="240" y="278" text-anchor="middle">smash the barometer: rain does not change</text>
</svg>
<figcaption>Seeing mixes in who chose the drug; doing sets the drug by hand, which cuts every arrow into it.</figcaption>
</figure>

**Do-calculus** is set of three algebraic rules Pearl proved complete — if causal effect can be computed from observational data plus causal diagram, these rules get you there. Rules tell you when you can swap, insert, or remove do-operators in probability expressions. Each rule matches graphical condition on DAG: whether certain paths stay blocked when you remove or add edges.

Practical payoff is huge. In many real-world cases, randomized controlled trial is impossible or unethical. Do-calculus tells you whether causal question can be answered from observational data alone, given assumptions about causal structure. If yes, it gives exact adjustment formula.

### Counterfactuals

Counterfactuals are Pearl’s third rung and most philosophically loaded. “If this specific patient had taken drug, would they have recovered?” Not population-level question. One individual. One alternate timeline.

Mechanics work in three steps. First, use observed patient data to *abduct* — infer unobserved variables like latent health state. Second, *intervene* — change treatment in model. Third, *predict* — run modified model forward and see what would have happened. Simulation of reality, then replay with one variable changed.

Counterfactuals matter for attribution, fairness, and legal reasoning: “was drug responsible for recovery?” “would this loan have been approved if applicant had different gender?” “would harm have occurred without defendant’s action?” They also depend hard on correct causal model. Wrong diagram, fictional counterfactual.

### Instrumental Variables

Sometimes experiment is impossible and causal effect is tangled with unmeasured confounders. **Instrumental variables** (IVs) offer clever side door around confounder.

Instrument Z must satisfy three conditions: affect treatment X, affect outcome Y *only through* X, and stay independent of unmeasured confounders. Classic example: distance to hospital as instrument for whether patient receives surgery. Patients closer to hospital are more likely to get surgery, and distance itself does not directly affect health outcomes except through surgery decision.

Back at clinic, imagine regional policy change makes some clinics stock new drug and others not. Whether patient’s nearest clinic stocks drug is instrument: affects whether patient receives drug, but does not directly affect health. Using this instrument, we can estimate drug’s causal effect without randomized trial.

<figure class="dg">
<svg viewBox="0 0 480 322" role="img" aria-label="Instrument Z, the nearest clinic stocks the drug, points to X, the patient gets the drug, which points to Y, recovery. Hidden health U points to both X and Y. There is no arrow from Z to Y and no link between Z and U."><title>Instrument Z, the nearest clinic stocks the drug, points to X, the patient gets the drug, which points to Y, recovery. Hidden health U points to both X and Y. There is no arrow from Z to Y and no link between Z and U.</title><desc>Z moves the drug but touches recovery only through the drug, and has no link to the hidden health U.</desc>
<defs><marker id="b1305fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1305fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="120" width="120" height="50" rx="5"/>
<text class="h" x="70" y="141.5" text-anchor="middle">Z</text>
<text class="s m" x="70" y="158.5" text-anchor="middle">clinic stocks</text>
<rect class="bx" x="180" y="120" width="120" height="50" rx="5"/>
<text class="h" x="240" y="141.5" text-anchor="middle">X</text>
<text class="s m" x="240" y="158.5" text-anchor="middle">gets drug</text>
<rect class="bxo" x="350" y="120" width="120" height="50" rx="5"/>
<text class="h" x="410" y="141.5" text-anchor="middle">Y</text>
<text class="s m" x="410" y="158.5" text-anchor="middle">recovers</text>
<rect class="bxw" x="265" y="20" width="120" height="50" rx="5"/>
<text class="h" x="325" y="41.5" text-anchor="middle">U</text>
<text class="s m" x="325" y="58.5" text-anchor="middle">hidden health</text>
<path class="la" d="M130,145 H178" marker-end="url(#b1305fa)"/>
<path class="la" d="M300,145 H348" marker-end="url(#b1305fa)"/>
<path class="lw" d="M300,70 L268,118" marker-end="url(#b1305fb)"/>
<path class="lw" d="M350,70 L382,118" marker-end="url(#b1305fb)"/>
<path class="ln dash" d="M70,170 V220 H410 V172"/>
<text class="wa" x="240" y="214" text-anchor="middle">✕</text>
<text class="s m" x="240" y="238" text-anchor="middle">no direct path Z → Y</text>
<path class="ln dash" d="M70,118 V45 H262"/>
<text class="wa" x="166" y="40" text-anchor="middle">✕</text>
<text class="s m" x="150" y="64" text-anchor="middle">no link Z, U</text>
<text class="s" x="10" y="270">1  Z moves X</text>
<text class="s" x="10" y="290">2  Z reaches Y only through X (untestable)</text>
<text class="s" x="10" y="310">3  Z is independent of U</text>
</svg>
<figcaption>Z moves the drug but touches recovery only through the drug, and has no link to the hidden health U.</figcaption>
</figure>

Finding good instruments is notoriously hard. Exclusion restriction — instrument affects outcome only through treatment — is fundamentally untestable. Need domain knowledge and honest argument. I have seen papers build careers on one clever instrumental variable, and seen published instruments destroyed by convincing counterargument about exclusion restriction violation.

## Bayesian Nonparametrics

Every clustering algorithm asks same annoying question: “How many clusters?” K-means needs K. Gaussian mixture models need K. You try K=3, K=5, K=10, stare at elbow plots, compute silhouette scores, then pick number that feels right. Nagging feeling remains: data should tell *you* cluster count, not other way around.

**Bayesian nonparametrics** formalizes that feeling. “Nonparametric” does not mean “no parameters” — it means parameter count grows with data. As more data arrives, model can invent new clusters if data demands it.

### The Dirichlet Process

**Dirichlet Process** (DP) is engine behind this. It is distribution over distributions — prior placed not on parameter value, but on entire probability distribution. Sounds abstract. Make it concrete with **Chinese Restaurant Process**, famous Bayesian statistics metaphor.

Imagine restaurant with infinitely many tables. First customer sits at table 1. Second customer either joins table 1, with probability proportional to current occupancy, or starts new table 2, with probability proportional to concentration parameter α. Third customer faces same choice: join table 1, join table 2, or start table 3, with probabilities weighted by occupancy and α.

Two things happen naturally. Popular tables get more popular — “rich get richer.” New tables keep appearing, but slower over time. Concentration parameter α controls balance: large α means frequent new tables and many small clusters, small α means customers pile onto existing tables and form few large clusters. Final table count is never fixed in advance. Data decides.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Chinese Restaurant Process with alpha 1 and 5 seated customers: table 1 has 3, table 2 has 2. The next customer joins table 1 with probability 3 over 6, table 2 with 2 over 6, or a new table with 1 over 6."><title>Chinese Restaurant Process with alpha 1 and 5 seated customers: table 1 has 3, table 2 has 2. The next customer joins table 1 with probability 3 over 6, table 2 with 2 over 6, or a new table with 1 over 6.</title><desc>Busy tables pull new customers harder (rich get richer), and α keeps a door open for a new table.</desc>
<text class="h" x="10" y="22">α = 1, five customers seated</text>
<circle class="bxa" cx="90" cy="92" r="30"/>
<circle class="fa" cx="90" cy="50" r="6"/>
<circle class="fa" cx="126.373" cy="113" r="6"/>
<circle class="fa" cx="53.6269" cy="113" r="6"/>
<text class="s" x="90" y="97" text-anchor="middle">1</text>
<circle class="bxa" cx="230" cy="92" r="30"/>
<circle class="fa" cx="230" cy="50" r="6"/>
<circle class="fa" cx="230" cy="134" r="6"/>
<text class="s" x="230" y="97" text-anchor="middle">2</text>
<circle class="bx dash" cx="370" cy="92" r="30"/>
<text class="s" x="370" y="97" text-anchor="middle">new</text>
<text class="s m" x="10" y="176">where does customer 6 sit?</text>
<rect class="bxa" x="60" y="190" width="180" height="34"/>
<text class="s" x="150" y="212" text-anchor="middle">join 1: 3/6</text>
<rect class="bxa" x="240" y="190" width="120" height="34"/>
<text class="s" x="300" y="212" text-anchor="middle">join 2: 2/6</text>
<rect class="bx" x="360" y="190" width="60" height="34"/>
<text class="s" x="390" y="212" text-anchor="middle">new 1/6</text>
<text class="s mono" x="10" y="254">P(table k) = nₖ / (n + α)</text>
<text class="s mono" x="10" y="274">P(new) = α / (n + α), here n = 5</text>
<text class="s m" x="10" y="294">bigger α: more new tables, more clusters</text>
</svg>
<figcaption>Busy tables pull new customers harder (rich get richer), and α keeps a door open for a new table.</figcaption>
</figure>

In practice, **Dirichlet Process Mixture Model** (DPMM) uses this as prior for mixture of Gaussians, or another distribution family. Result: clustering algorithm that infers cluster count alongside cluster parameters. Beautiful in theory. In practice, fitting DPMMs is computationally expensive and sensitive to α and base distribution. For most production clustering, running K-means for K=2 through K=20 and picking best model is faster and more stable. DP shines when cluster count is scientifically meaningful — how many distinct cell types exist in tissue sample? how many topics recur in corpus? — not mere hyperparameter.

Sibling called **Indian Buffet Process** (IBP) does for features what DP does for clusters. Instead of assigning each data point to one cluster, IBP lets each data point have any number of latent features, and total feature count grows with data. Used in latent factor models when underlying factor count is unknown.

## Information Geometry

I do not claim deep intuition for Riemannian manifolds. But core idea made information geometry click for me: what does it mean for two probability distributions to be “close”?

Treat each probability distribution as point. Space of all distributions becomes landscape — **statistical manifold**. On flat landscape, moving one meter north changes terrain same way everywhere. Distribution landscape is not flat. Near some distributions, tiny parameter change causes huge shift in predicted probabilities. Near others, large parameter change barely matters.

**Fisher information metric** is natural way to measure distance on this curved landscape. It comes from Fisher information matrix, which captures how sensitive likelihood is to parameter changes. High Fisher information in one direction means data is very informative about parameter — steep landscape. Low Fisher information means data does not care much — flat landscape.

This connects directly to optimization. Standard gradient descent treats parameter space as flat — every direction gets same treatment. **Natural gradient descent** uses Fisher information metric to adjust step sizes based on actual curvature of distribution space. Like navigating with flat map versus topographic map. Flat map can make you take huge step in direction that barely changes predictions and tiny step in direction that matters. Natural gradient corrects this.

Update rule is elegant: instead of θ′ = θ − η ∇L, use θ′ = θ − η F⁻¹∇L, where F is Fisher information matrix. In practice, computing F⁻¹ for large network is expensive, so approximations like K-FAC exist. Natural gradient is theoretical ideal. Algorithms like Adam are rough approximations.

Information geometry also deepens our view of KL divergence. KL divergence between two nearby distributions is approximately half squared distance under Fisher metric. Infinitesimal version of same idea. This is why KL divergence is not symmetric — landscape curvature differs by direction.

## PAC-Bayes Bounds

Learning theory keeps asking one haunting question: why do overparameterized neural networks generalize at all? Classical theory says model with more parameters than data points should memorize training set and fail on new data. Yet deep networks often have millions of parameters, train on thousands of examples, and still generalize. Classical bounds are vacuous — they predict generalization gaps above 100%, which is useless.

**PAC-Bayes bounds** give some of tightest non-vacuous generalization guarantees for stochastic and Bayesian learners. PAC means “Probably Approximately Correct.” Framework asks how likely learning algorithm is to produce hypothesis that stays approximately correct on new data.

Key insight is simple. Start with **prior** distribution P over hypotheses — belief before data. After training, you have **posterior** distribution Q. PAC-Bayes bound says test error for model drawn from Q is bounded by training error *plus* complexity term that grows like square root of KL(Q || P) divided by training example count.

Read that again. Complexity penalty is not parameter count. It is distance your posterior moved from prior. If prior is reasonable and training does not push weights far away, bound stays tight — regardless of parameter count. One of few theoretical tools that starts to explain why deep learning works.

I will be honest — math can feel impenetrable first time through. But intuition is almost common sense: if you did not change your mind much to fit data, you probably did not overfit. More contortion, less trust. PAC-Bayes makes that intuition precise.

Recent work produced PAC-Bayes bounds that are numerically useful — tight enough to predict test accuracy within few percentage points for some architectures. People also use them for model selection: choose model whose PAC-Bayes bound is tightest.

## Conformal Prediction

Everything so far needs assumptions. Bayesian methods assume prior. Parametric methods assume model family. Even PAC-Bayes bound assumes prior was chosen before data. **Conformal prediction** asks: can we get valid uncertainty quantification with almost no assumptions?

Answer: yes.

Setup is simple. Take any trained model — random forest, neural network, linear regression, whatever. Keep held-out calibration set unused in training. For each calibration example, compute **nonconformity score** — measure of how “strange” example is relative to model prediction. For regression, maybe absolute residual |y − ŷ|. For classification, maybe 1 minus predicted probability of true class.

Now new example arrives. You want 90% prediction interval. Sort calibration scores and take 90th percentile. That threshold defines interval. For regression: prediction ± threshold. For classification: include all classes whose predicted probability is at least 1 minus threshold.

Guarantee: if calibration data and future data come from same distribution — exchangeability assumption, weaker than independence — true label falls inside prediction set with at least specified coverage probability. Not approximately. Not asymptotically. At least, in finite sample.

Back to clinic. You trained model to predict patient blood pressure. On calibration set, compute residuals. For new patient, conformal prediction says: “I predict 130 mmHg, and I guarantee that 90% of time, true value falls in [118, 142].” Guarantee holds regardless of whether model is neural network or linear regression, whether data is Gaussian or heavy-tailed, whether model is well specified or totally wrong. Only requirement: new patient comes from same distribution as calibration patients.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Conformal prediction: 20 calibration residuals sorted from small to large; the 90th percentile is 12 mmHg. For a new patient predicted at 130 mmHg the interval is 130 plus or minus 12, from 118 to 142."><title>Conformal prediction: 20 calibration residuals sorted from small to large; the 90th percentile is 12 mmHg. For a new patient predicted at 130 mmHg the interval is 130 plus or minus 12, from 118 to 142.</title><desc>Sort the calibration errors, read off the 90% line (12 mmHg), and use it as the ± for every new prediction.</desc>
<text class="h" x="10" y="22">calibration: |y − ŷ| sorted</text>
<rect class="bx" x="30" y="162.55" width="16" height="7.45045"/>
<rect class="bx" x="51" y="160.137" width="16" height="9.8627"/>
<rect class="bx" x="72" y="157.343" width="16" height="12.657"/>
<rect class="bx" x="93" y="155.234" width="16" height="14.7663"/>
<rect class="bx" x="114" y="153.302" width="16" height="16.6978"/>
<rect class="bx" x="135" y="151.999" width="16" height="18.001"/>
<rect class="bx" x="156" y="146.339" width="16" height="23.6609"/>
<rect class="bx" x="177" y="136.868" width="16" height="33.1318"/>
<rect class="bx" x="198" y="136.469" width="16" height="33.5314"/>
<rect class="bx" x="219" y="131.359" width="16" height="38.6415"/>
<rect class="bx" x="240" y="130.589" width="16" height="39.4105"/>
<rect class="bx" x="261" y="127.805" width="16" height="42.1947"/>
<rect class="bx" x="282" y="124.201" width="16" height="45.7989"/>
<rect class="bx" x="303" y="119.834" width="16" height="50.1655"/>
<rect class="bx" x="324" y="113.756" width="16" height="56.2436"/>
<rect class="bx" x="345" y="112.245" width="16" height="57.7546"/>
<rect class="bx" x="366" y="102.341" width="16" height="67.6593"/>
<rect class="bx" x="387" y="100.119" width="16" height="69.8809"/>
<rect class="bxw" x="408" y="75.5" width="16" height="94.5"/>
<rect class="bxw" x="429" y="51" width="16" height="119"/>
<path class="la dash" d="M24,86 H460"/>
<text class="s ac" x="30" y="80">90th percentile = 12</text>
<path class="ln" d="M24,170 H460"/>
<text class="s m" x="30" y="188">18 of 20 below the line</text>
<text class="h" x="10" y="222">new patient</text>
<path class="ln" d="M60,270 H460"/>
<path class="ln" d="M60,270 v5"/>
<text class="s m" x="60" y="292" text-anchor="middle">110</text>
<path class="ln" d="M140,270 v5"/>
<text class="s m" x="140" y="292" text-anchor="middle">118</text>
<path class="ln" d="M260,270 v5"/>
<text class="s m" x="260" y="292" text-anchor="middle">130</text>
<path class="ln" d="M380,270 v5"/>
<text class="s m" x="380" y="292" text-anchor="middle">142</text>
<path class="ln" d="M460,270 v5"/>
<text class="s m" x="460" y="292" text-anchor="middle">150</text>
<path class="lo" d="M140,256 H380 M140,248 v16 M380,248 v16"/>
<circle class="fa" cx="260" cy="256" r="5"/>
<text class="s ac" x="260" y="240" text-anchor="middle">130 ± 12 mmHg</text>
<text class="s m" x="460" y="312" text-anchor="end">mmHg</text>
</svg>
<figcaption>Sort the calibration errors, read off the 90% line (12 mmHg), and use it as the ± for every new prediction.</figcaption>
</figure>

Extraordinary property. No other uncertainty quantification method offers this kind of distribution-free, model-agnostic guarantee.

Catch: conformal prediction says nothing about whether intervals are *tight*. Terrible model gives wide intervals, which is honest. Good model gives narrow ones, which is useful. Conformal prediction guarantees coverage, not informativeness. But where guarantee matters — regulatory compliance, safety-critical systems, clinical trials — airtight coverage promise is valuable.

Conformal prediction has quietly grown since about 2020, with libraries like `MAPIE` making it accessible in Python. Learn it once, start seeing uses everywhere.

## Recall
1. How does MC Dropout get an uncertainty estimate, and what is its main cost?
2. Where does the Laplace approximation get the shape of its Gaussian, and when does it fail?
3. What is the difference between KL(q || p) used by VI and KL(p || q) used by EP?
4. What is the difference between P(recovery | drug) and P(recovery | do(drug))?
5. In the Chinese Restaurant Process, what does the concentration parameter α control?
6. What does the PAC-Bayes complexity term measure instead of parameter count?
7. What does conformal prediction guarantee, and what does it not guarantee?

<details><summary>Answers</summary>

1. Keep dropout on at test time, run the input many times, and use the mean as the estimate and the standard deviation as the uncertainty. Cost: many forward passes instead of one.
2. From the Hessian (curvature) of the loss at the trained weights; the inverse Hessian is the covariance. It fails when the true posterior is multimodal.
3. KL(q || p) is mode-seeking: q covers one hump. KL(p || q) is mass-covering: q stretches to cover everything.
4. The first is an observed association, which confounders such as severity can bias. The second is the effect of an intervention that forces the drug on every patient and breaks the arrows into the treatment.
5. The balance between new tables and existing tables: large α gives many small clusters, small α gives few large clusters.
6. KL(Q || P), how far the posterior moved from the prior.
7. With exchangeable data, the true label falls in the prediction set with at least the stated coverage, in finite samples, for any model. It does not guarantee that the intervals are tight.

</details>

## Related on BackpropBytes
- [05 Deep Learning](../parts/05-deep-learning.html)
- [143 — Prereq: Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
