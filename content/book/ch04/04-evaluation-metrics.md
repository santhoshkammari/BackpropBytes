# Evaluation Metrics

## Idea
A metric is a scorecard, and the wrong scorecard can make a useless model look great. This section shows what each classification, regression, and ranking metric measures, and how to pick the one tied to the real cost of mistakes.

## Picture
```mermaid
flowchart TD
    accTitle: Evaluation Metrics
    accDescr: Flowchart: Confusion matrix: TP, FP, FN, TN; Accuracy: balanced classes only; Precision: false alarms are costly; Recall: misses are dangerous; F1 and F-beta; MCC: uses all four ...
  CM["Confusion matrix: TP, FP, FN, TN"] --> ACC["Accuracy: balanced classes only"]
  CM --> P["Precision: false alarms are costly"]
  CM --> R["Recall: misses are dangerous"]
  P --> F1["F1 and F-beta"]
  R --> F1
  CM --> MCC["MCC: uses all four cells"]
  S["Scores and probabilities"] --> TH["Threshold: pick by business cost"]
  S --> ROC["ROC-AUC and PR-AUC"]
  S --> LL["Log loss and calibration"]
  REG["Regression"] --> RM["MAE, RMSE, R², MAPE"]
  RANK["Ranking"] --> RK["MRR, MAP, NDCG"]
```

Fraud detector scored 99% accuracy in testing. Production caught zero fraud. Model learned predict "not fraud" for every transaction, and 1% fraud rate made that look brilliant on paper. That sent me digging into what accuracy actually measured.

**Evaluation metrics** are scorecards for model performance. Origin: signal detection theory in 1940s — radar operators separating enemy planes from birds. Medicine, information retrieval, and machine learning kept refining them. Core question stays same: are predictions any good?

## The Four Buckets

Every classification metric in career is arithmetic on four numbers. Every one. Need see where those numbers come from, because once you see four buckets, rest is deciding which ratios matter.

Scenario for whole section. You work at bank building fraud detection. Out of 10,000 daily transactions, about 100 are fraudulent — 1% fraud rate. You run trained model on test set, and it predicts "fraud" or "not fraud" for each transaction. Some predictions are right, some wrong. That gives four outcomes.

|  | **Predicted "Fraud"** | **Predicted "Legit"** |
|---|---|---|
| **Actually Fraud** | True Positive (TP) — caught real thief | False Negative (FN) — missed real thief |
| **Actually Legit** | False Positive (FP) — false alarm on honest customer | True Negative (TN) — left legit transaction alone |

That is **confusion matrix**. Most confusion in metrics comes from not knowing which cells metric cares about and which it ignores.

Add numbers. Model catches 85 of 100 frauds, misses 15, and wrongly flags 50 legitimate transactions.

```python
import numpy as np
from sklearn.metrics import confusion_matrix

y_true = np.array([1]*100 + [0]*9900)

y_pred = np.zeros(10000, dtype=int)
y_pred[:85] = 1      # catches 85 of 100 frauds
y_pred[100:150] = 1  # 50 false alarms on legit transactions

cm = confusion_matrix(y_true, y_pred)
# [[9850,   50],    ← TN=9850, FP=50
#  [  15,   85]]    ← FN=15,   TP=85
```

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Confusion matrix for 10,000 transactions: 85 true positives, 15 false negatives, 50 false positives and 9,850 true negatives, with row totals 100 and 9,900."><title>Confusion matrix for 10,000 transactions: 85 true positives, 15 false negatives, 50 false positives and 9,850 true negatives, with row totals 100 and 9,900.</title><desc>Every classification metric is a ratio of these four counts.</desc>
<text class="s m" x="200" y="36" text-anchor="middle">said fraud</text>
<text class="s m" x="340" y="36" text-anchor="middle">said legit</text>
<text class="s m" x="440" y="36" text-anchor="middle">total</text>
<rect class="bxo" x="130" y="48" width="140" height="70" rx="5"/>
<text x="200" y="78.4" text-anchor="middle">TP 85</text>
<text class="s m" x="200" y="95.9" text-anchor="middle">caught thief</text>
<rect class="bxw" x="270" y="48" width="140" height="70" rx="5"/>
<text x="340" y="78.4" text-anchor="middle">FN 15</text>
<text class="s m" x="340" y="95.9" text-anchor="middle">missed thief</text>
<rect class="bxw" x="130" y="118" width="140" height="70" rx="5"/>
<text x="200" y="148.4" text-anchor="middle">FP 50</text>
<text class="s m" x="200" y="165.9" text-anchor="middle">false alarm</text>
<rect class="bx" x="270" y="118" width="140" height="70" rx="5"/>
<text x="340" y="148.4" text-anchor="middle">TN 9850</text>
<text class="s m" x="340" y="165.9" text-anchor="middle">left alone</text>
<text x="20" y="88">is fraud</text>
<text x="20" y="158">is legit</text>
<text class="s" x="440" y="88" text-anchor="middle">100</text>
<text class="s" x="440" y="158" text-anchor="middle">9900</text>
<text class="s" x="200" y="208" text-anchor="middle">135</text>
<text class="s" x="340" y="208" text-anchor="middle">9865</text>
<text class="s" x="440" y="208" text-anchor="middle">10000</text>
<text class="s m" x="20" y="208">total</text>
</svg>
<figcaption>Every classification metric is a ratio of these four counts.</figcaption>
</figure>

Four cells. Whole game. Next step: choose numerator and denominator.

## The Accuracy Trap

Most natural metric is **accuracy**: how many predictions were right overall?

`Accuracy = (TP + TN) / (TP + TN + FP + FN)`

In fraud scenario: (85 + 9850) / 10000 = 99.35%. Sounds fantastic. Trap snaps shut here. A model that does *nothing* — prints `return "not fraud"` for every transaction, with no fraud signal at all — scores 99.0%. Our "good" model beats total ignorance by 0.35 percentage points.

<figure class="dg">
<svg viewBox="0 0 480 184" role="img" aria-label="Our model scores 99.35 percent accuracy and 85 percent recall. A model that always says legit scores 99.0 percent accuracy and 0 percent recall."><title>Our model scores 99.35 percent accuracy and 85 percent recall. A model that always says legit scores 99.0 percent accuracy and 0 percent recall.</title><desc>Accuracy barely tells the two models apart; recall shows one of them catches nothing.</desc>
<text class="h" x="20" y="22">Accuracy hides the gap</text>
<text class="s m" x="150" y="48">accuracy</text>
<text class="s m" x="320" y="48">recall</text>
<text class="s" x="20" y="74">our model</text>
<text class="s" x="20" y="114">always legit</text>
<rect class="bx" x="150" y="58" width="139.09" height="24" rx="2"/>
<text class="s" x="156" y="75">99.35%</text>
<rect class="bxo" x="320" y="58" width="119" height="24" rx="2"/>
<text class="s" x="326" y="75">85%</text>
<rect class="bx" x="150" y="98" width="138.6" height="24" rx="2"/>
<text class="s" x="156" y="115">99.0%</text>
<line class="lw" x1="320" y1="96" x2="320" y2="124"/>
<text class="s wa" x="326" y="115">0%</text>
<text class="s m" x="150" y="146">gap: 0.35 points</text>
<text class="s ok" x="320" y="146">gap: 85 points</text>
<text class="s m" x="20" y="176">1% fraud: doing nothing scores 99%</text>
</svg>
<figcaption>Accuracy barely tells the two models apart; recall shows one of them catches nothing.</figcaption>
</figure>

Problem is structural: accuracy gives equal credit for every correct prediction. Legit transaction right = one point. Fraud caught = one point. When 99% of transactions are legitimate, majority class drowns everything that matters.

Courtroom analogy. Judge always says "not guilty." In world where 99% of defendants are innocent, judge gets 99% accuracy. Judge is useless. Accuracy works when classes are roughly balanced — cats versus dogs at 50/50. Once one class dominates, accuracy rewards laziness. Need better metric.

## Precision — The Courtroom Standard

Same courtroom. One justice philosophy says: "It is better that ten guilty persons escape than that one innocent suffer." That is **precision**.

`Precision = TP / (TP + FP)`

Of all transactions model flagged as fraud, how many really were? Here: 85 / (85 + 50) = 63%. About 4 in 10 alarms are false. If human fraud analyst investigates every flag, 63% precision means a third of day goes to ghosts. Expensive. Trust erodes. After weeks of false alarms, analyst starts ignoring flags.

Precision matters most when false alarm cost is high. Spam filter sends legal contract to junk — false positive, deal risk. Content moderation removes legit post — false positive, trust loss. Criminal justice convicts innocent person — false positive, human life cost.

Precision limitation: easy to game. Model can hit 100% precision by being absurdly cautious — flag fraud only at 99.99% certainty. You flag three transactions a year, get all three right, miss other 97 frauds. Precision alone is half story.

## Recall — The Cancer Screening Standard

Opposite philosophy says: "Never let a guilty person walk free, no matter the cost." That is **recall**.

`Recall = TP / (TP + FN)`

Of all actual frauds, how many did we catch? Model: 85 / (85 + 15) = 85%. Fifteen fraudulent transactions slipped through. At $5,000 per fraud, that is $75,000 lost today alone.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="The same matrix. Precision reads down the said-fraud column: 85 of 135 is 63 percent. Recall reads across the is-fraud row: 85 of 100 is 85 percent."><title>The same matrix. Precision reads down the said-fraud column: 85 of 135 is 63 percent. Recall reads across the is-fraud row: 85 of 100 is 85 percent.</title><desc>Precision looks down the flagged column; recall looks across the real-fraud row. Both share TP.</desc>
<text class="s m" x="170" y="36" text-anchor="middle">said fraud</text>
<text class="s m" x="290" y="36" text-anchor="middle">said legit</text>
<rect class="bxo" x="110" y="50" width="120" height="56" rx="5"/>
<text x="170" y="81.9" text-anchor="middle">TP 85</text>
<rect class="bx" x="230" y="50" width="120" height="56" rx="5"/>
<text x="290" y="81.9" text-anchor="middle">FN 15</text>
<rect class="bx" x="110" y="106" width="120" height="56" rx="5"/>
<text x="170" y="137.9" text-anchor="middle">FP 50</text>
<rect class="bx" x="230" y="106" width="120" height="56" rx="5"/>
<text x="290" y="137.9" text-anchor="middle">TN 9850</text>
<text class="s" x="20" y="83">is fraud</text>
<text class="s" x="20" y="139">is legit</text>
<rect class="la" x="106" y="46" width="128" height="124" rx="3"/>
<rect class="lo dash" x="102" y="42" width="254" height="70" rx="3"/>
<text class="s ok" x="366" y="74">recall</text>
<text class="s ok" x="366" y="92">85/100 = 85%</text>
<text class="s ac" x="170" y="192" text-anchor="middle">precision</text>
<text class="s ac" x="170" y="210" text-anchor="middle">85/135 = 63%</text>
<text class="s m" x="20" y="238">precision: of flagged, how many real</text>
<text class="s m" x="20" y="256">recall: of real ones, how many flagged</text>
</svg>
<figcaption>Precision looks down the flagged column; recall looks across the real-fraud row. Both share TP.</figcaption>
</figure>

Recall matters most when missing positive is dangerous or expensive. Cancer screening — false negative means tumor goes undetected. Airport security — threat gets through. Manufacturing quality control — defective part reaches customer.

Recall has opposite gaming problem. You can get 100% recall trivially: flag every transaction as fraud. You catch all 100 frauds. You also flag 9,900 legitimate transactions, and precision becomes 100/10000 = 1%. Fraud team quits. Customers cancel cards. Recall alone is other half.

## The Smoke Detector Dial

What ties precision and recall together mechanically took me a while to feel, not just memorize.

Most classifiers do not output hard yes or no. They output probability — score between 0 and 1 for how suspicious transaction looks. Score 0.92 means model thinks fraud is likely. Score 0.15 means legit is likely. To turn score into prediction, pick **threshold**: anything above threshold becomes fraud.

Smoke detector analogy. Crank sensitivity up: catches every fire, smoldering wire, hint of smoke. Also screams for toast, hot shower, boiling water. High recall, low precision. Turn dial down: no toast alarms, no shower alarms. Also stays quiet until house is fully engulfed. High precision, low recall.

No setting gives both. Not metric flaw — fundamental property of turning continuous score into binary decision. Right setting depends on which mistake is more dangerous in your situation. Business question, not statistics question.

```text
Score ->
  |                                   ______  Precision
  |  ____                       _____/
  |      \____             ____/
  |           \___   ____/
  |               \ /
  |                X   <- Crossover
  |           ____/ \____
  |      ____/           \____
  |  ___/                     \______  Recall
  +---------------------------------------> Threshold (low -> high) ->
```

Raise threshold. Precision rises because false alarms drop. Recall falls because misses rise. Both stay mechanically linked — smoke detector cannot be perfectly cautious and perfectly aggressive.

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="Two score humps, legit on the left and fraud on the right, with a threshold line. Fraud scores right of the line are caught, fraud scores left of it are missed, and legit scores right of it are false alarms."><title>Two score humps, legit on the left and fraud on the right, with a threshold line. Fraud scores right of the line are caught, fraud scores left of it are missed, and legit scores right of it are false alarms.</title><desc>The threshold cuts both humps: move it right and false alarms shrink but misses grow.</desc>
<path class="bxw" d="M240.0,200.0 L240.0,160.2 L242.5,163.1 L245.0,165.8 L247.5,168.4 L250.0,170.9 L252.5,173.3 L255.0,175.5 L257.5,177.6 L260.0,179.5 L262.5,181.4 L265.0,183.1 L267.5,184.7 L270.0,186.1 L272.5,187.5 L275.0,188.7 L277.5,189.9 L280.0,190.9 L282.5,191.9 L285.0,192.8 L287.5,193.6 L290.0,194.3 L292.5,194.9 L295.0,195.5 L297.5,196.1 L300.0,196.5 L302.5,197.0 L305.0,197.3 L307.5,197.7 L310.0,198.0 L312.5,198.2 L315.0,198.5 L317.5,198.7 L320.0,198.9 L322.5,199.0 L325.0,199.2 L327.5,199.3 L330.0,199.4 L332.5,199.5 L335.0,199.5 L337.5,199.6 L340.0,199.7 L342.5,199.7 L345.0,199.8 L347.5,199.8 L350.0,199.8 L352.5,199.9 L355.0,199.9 L357.5,199.9 L360.0,199.9 L362.5,199.9 L365.0,199.9 L367.5,200.0 L370.0,200.0 L372.5,200.0 L375.0,200.0 L377.5,200.0 L380.0,200.0 L382.5,200.0 L385.0,200.0 L387.5,200.0 L390.0,200.0 L392.5,200.0 L395.0,200.0 L397.5,200.0 L400.0,200.0 L402.5,200.0 L405.0,200.0 L407.5,200.0 L410.0,200.0 L412.5,200.0 L415.0,200.0 L417.5,200.0 L420.0,200.0 L422.5,200.0 L425.0,200.0 L427.5,200.0 L430.0,200.0 L432.5,200.0 L435.0,200.0 L437.5,200.0 L440.0,200.0 L440.0,200.0z"/>
<path class="bxw" d="M40.0,200.0 L40.0,200.0 L42.5,200.0 L45.0,200.0 L47.5,200.0 L50.0,200.0 L52.5,200.0 L55.0,200.0 L57.5,200.0 L60.0,200.0 L62.5,200.0 L65.0,200.0 L67.5,200.0 L70.0,200.0 L72.5,200.0 L75.0,200.0 L77.5,200.0 L80.0,200.0 L82.5,200.0 L85.0,200.0 L87.5,200.0 L90.0,200.0 L92.5,200.0 L95.0,200.0 L97.5,200.0 L100.0,200.0 L102.5,200.0 L105.0,200.0 L107.5,200.0 L110.0,200.0 L112.5,200.0 L115.0,199.9 L117.5,199.9 L120.0,199.9 L122.5,199.9 L125.0,199.9 L127.5,199.9 L130.0,199.8 L132.5,199.8 L135.0,199.8 L137.5,199.7 L140.0,199.7 L142.5,199.6 L145.0,199.5 L147.5,199.5 L150.0,199.4 L152.5,199.3 L155.0,199.2 L157.5,199.0 L160.0,198.9 L162.5,198.7 L165.0,198.5 L167.5,198.2 L170.0,198.0 L172.5,197.7 L175.0,197.3 L177.5,197.0 L180.0,196.5 L182.5,196.1 L185.0,195.5 L187.5,194.9 L190.0,194.3 L192.5,193.6 L195.0,192.8 L197.5,191.9 L200.0,190.9 L202.5,189.9 L205.0,188.7 L207.5,187.5 L210.0,186.1 L212.5,184.7 L215.0,183.1 L217.5,181.4 L220.0,179.5 L222.5,177.6 L225.0,175.5 L227.5,173.3 L230.0,170.9 L232.5,168.4 L235.0,165.8 L237.5,163.1 L240.0,160.2 L240.0,200.0z"/>
<path class="bxo" d="M240.0,200.0 L240.0,160.2 L242.5,157.2 L245.0,154.1 L247.5,150.8 L250.0,147.5 L252.5,144.0 L255.0,140.5 L257.5,136.9 L260.0,133.2 L262.5,129.5 L265.0,125.7 L267.5,121.9 L270.0,118.1 L272.5,114.3 L275.0,110.6 L277.5,106.9 L280.0,103.3 L282.5,99.8 L285.0,96.4 L287.5,93.1 L290.0,89.9 L292.5,87.0 L295.0,84.2 L297.5,81.6 L300.0,79.3 L302.5,77.2 L305.0,75.3 L307.5,73.7 L310.0,72.4 L312.5,71.3 L315.0,70.6 L317.5,70.2 L320.0,70.0 L322.5,70.2 L325.0,70.6 L327.5,71.3 L330.0,72.4 L332.5,73.7 L335.0,75.3 L337.5,77.2 L340.0,79.3 L342.5,81.6 L345.0,84.2 L347.5,87.0 L350.0,89.9 L352.5,93.1 L355.0,96.4 L357.5,99.8 L360.0,103.3 L362.5,106.9 L365.0,110.6 L367.5,114.3 L370.0,118.1 L372.5,121.9 L375.0,125.7 L377.5,129.5 L380.0,133.2 L382.5,136.9 L385.0,140.5 L387.5,144.0 L390.0,147.5 L392.5,150.8 L395.0,154.1 L397.5,157.2 L400.0,160.2 L402.5,163.1 L405.0,165.8 L407.5,168.4 L410.0,170.9 L412.5,173.3 L415.0,175.5 L417.5,177.6 L420.0,179.5 L422.5,181.4 L425.0,183.1 L427.5,184.7 L430.0,186.1 L432.5,187.5 L435.0,188.7 L437.5,189.9 L440.0,190.9 L440.0,200.0z"/>
<path class="ln" d="M40.0,190.9 L42.5,189.9 L45.0,188.7 L47.5,187.5 L50.0,186.1 L52.5,184.7 L55.0,183.1 L57.5,181.4 L60.0,179.5 L62.5,177.6 L65.0,175.5 L67.5,173.3 L70.0,170.9 L72.5,168.4 L75.0,165.8 L77.5,163.1 L80.0,160.2 L82.5,157.2 L85.0,154.1 L87.5,150.8 L90.0,147.5 L92.5,144.0 L95.0,140.5 L97.5,136.9 L100.0,133.2 L102.5,129.5 L105.0,125.7 L107.5,121.9 L110.0,118.1 L112.5,114.3 L115.0,110.6 L117.5,106.9 L120.0,103.3 L122.5,99.8 L125.0,96.4 L127.5,93.1 L130.0,89.9 L132.5,87.0 L135.0,84.2 L137.5,81.6 L140.0,79.3 L142.5,77.2 L145.0,75.3 L147.5,73.7 L150.0,72.4 L152.5,71.3 L155.0,70.6 L157.5,70.2 L160.0,70.0 L162.5,70.2 L165.0,70.6 L167.5,71.3 L170.0,72.4 L172.5,73.7 L175.0,75.3 L177.5,77.2 L180.0,79.3 L182.5,81.6 L185.0,84.2 L187.5,87.0 L190.0,89.9 L192.5,93.1 L195.0,96.4 L197.5,99.8 L200.0,103.3 L202.5,106.9 L205.0,110.6 L207.5,114.3 L210.0,118.1 L212.5,121.9 L215.0,125.7 L217.5,129.5 L220.0,133.2 L222.5,136.9 L225.0,140.5 L227.5,144.0 L230.0,147.5 L232.5,150.8 L235.0,154.1 L237.5,157.2 L240.0,160.2 L242.5,163.1 L245.0,165.8 L247.5,168.4 L250.0,170.9 L252.5,173.3 L255.0,175.5 L257.5,177.6 L260.0,179.5 L262.5,181.4 L265.0,183.1 L267.5,184.7 L270.0,186.1 L272.5,187.5 L275.0,188.7 L277.5,189.9 L280.0,190.9 L282.5,191.9 L285.0,192.8 L287.5,193.6 L290.0,194.3 L292.5,194.9 L295.0,195.5 L297.5,196.1 L300.0,196.5 L302.5,197.0 L305.0,197.3 L307.5,197.7 L310.0,198.0 L312.5,198.2 L315.0,198.5 L317.5,198.7 L320.0,198.9 L322.5,199.0 L325.0,199.2 L327.5,199.3 L330.0,199.4 L332.5,199.5 L335.0,199.5 L337.5,199.6 L340.0,199.7 L342.5,199.7 L345.0,199.8 L347.5,199.8 L350.0,199.8 L352.5,199.9 L355.0,199.9 L357.5,199.9 L360.0,199.9 L362.5,199.9 L365.0,199.9 L367.5,200.0 L370.0,200.0 L372.5,200.0 L375.0,200.0 L377.5,200.0 L380.0,200.0 L382.5,200.0 L385.0,200.0 L387.5,200.0 L390.0,200.0 L392.5,200.0 L395.0,200.0 L397.5,200.0 L400.0,200.0 L402.5,200.0 L405.0,200.0 L407.5,200.0 L410.0,200.0 L412.5,200.0 L415.0,200.0 L417.5,200.0 L420.0,200.0 L422.5,200.0 L425.0,200.0 L427.5,200.0 L430.0,200.0 L432.5,200.0 L435.0,200.0 L437.5,200.0 L440.0,200.0"/>
<path class="ln" d="M40.0,200.0 L42.5,200.0 L45.0,200.0 L47.5,200.0 L50.0,200.0 L52.5,200.0 L55.0,200.0 L57.5,200.0 L60.0,200.0 L62.5,200.0 L65.0,200.0 L67.5,200.0 L70.0,200.0 L72.5,200.0 L75.0,200.0 L77.5,200.0 L80.0,200.0 L82.5,200.0 L85.0,200.0 L87.5,200.0 L90.0,200.0 L92.5,200.0 L95.0,200.0 L97.5,200.0 L100.0,200.0 L102.5,200.0 L105.0,200.0 L107.5,200.0 L110.0,200.0 L112.5,200.0 L115.0,199.9 L117.5,199.9 L120.0,199.9 L122.5,199.9 L125.0,199.9 L127.5,199.9 L130.0,199.8 L132.5,199.8 L135.0,199.8 L137.5,199.7 L140.0,199.7 L142.5,199.6 L145.0,199.5 L147.5,199.5 L150.0,199.4 L152.5,199.3 L155.0,199.2 L157.5,199.0 L160.0,198.9 L162.5,198.7 L165.0,198.5 L167.5,198.2 L170.0,198.0 L172.5,197.7 L175.0,197.3 L177.5,197.0 L180.0,196.5 L182.5,196.1 L185.0,195.5 L187.5,194.9 L190.0,194.3 L192.5,193.6 L195.0,192.8 L197.5,191.9 L200.0,190.9 L202.5,189.9 L205.0,188.7 L207.5,187.5 L210.0,186.1 L212.5,184.7 L215.0,183.1 L217.5,181.4 L220.0,179.5 L222.5,177.6 L225.0,175.5 L227.5,173.3 L230.0,170.9 L232.5,168.4 L235.0,165.8 L237.5,163.1 L240.0,160.2 L242.5,157.2 L245.0,154.1 L247.5,150.8 L250.0,147.5 L252.5,144.0 L255.0,140.5 L257.5,136.9 L260.0,133.2 L262.5,129.5 L265.0,125.7 L267.5,121.9 L270.0,118.1 L272.5,114.3 L275.0,110.6 L277.5,106.9 L280.0,103.3 L282.5,99.8 L285.0,96.4 L287.5,93.1 L290.0,89.9 L292.5,87.0 L295.0,84.2 L297.5,81.6 L300.0,79.3 L302.5,77.2 L305.0,75.3 L307.5,73.7 L310.0,72.4 L312.5,71.3 L315.0,70.6 L317.5,70.2 L320.0,70.0 L322.5,70.2 L325.0,70.6 L327.5,71.3 L330.0,72.4 L332.5,73.7 L335.0,75.3 L337.5,77.2 L340.0,79.3 L342.5,81.6 L345.0,84.2 L347.5,87.0 L350.0,89.9 L352.5,93.1 L355.0,96.4 L357.5,99.8 L360.0,103.3 L362.5,106.9 L365.0,110.6 L367.5,114.3 L370.0,118.1 L372.5,121.9 L375.0,125.7 L377.5,129.5 L380.0,133.2 L382.5,136.9 L385.0,140.5 L387.5,144.0 L390.0,147.5 L392.5,150.8 L395.0,154.1 L397.5,157.2 L400.0,160.2 L402.5,163.1 L405.0,165.8 L407.5,168.4 L410.0,170.9 L412.5,173.3 L415.0,175.5 L417.5,177.6 L420.0,179.5 L422.5,181.4 L425.0,183.1 L427.5,184.7 L430.0,186.1 L432.5,187.5 L435.0,188.7 L437.5,189.9 L440.0,190.9"/>
<line class="ln" x1="40" y1="200" x2="440" y2="200"/>
<path class="la" d="M240.0,200 V44"/>
<text class="s ac" x="240" y="38" text-anchor="middle">threshold 0.5</text>
<text class="s" x="160" y="62" text-anchor="middle">legit</text>
<text class="s" x="320" y="62" text-anchor="middle">fraud</text>
<text class="s ok" x="336" y="160" text-anchor="middle">TP</text>
<text class="s wa" x="208" y="224" text-anchor="middle">FN</text>
<path class="ln" d="M216.0,212 L224.0,196"/>
<text class="s wa" x="272" y="224" text-anchor="middle">FP</text>
<path class="ln" d="M264.0,212 L256.0,196"/>
<text class="s m" x="40" y="224">0</text>
<text class="s m" x="440" y="224" text-anchor="end">1</text>
<text class="s m" x="240" y="252" text-anchor="middle">raise it: FP down, FN up · not to scale</text>
</svg>
<figcaption>The threshold cuts both humps: move it right and false alarms shrink but misses grow.</figcaption>
</figure>

We will return to smoke detector dial in threshold selection. For now: can one number compress precision–recall tradeoff?

## F1 and the Harmonic Mean Trick

**F1 score** tries to capture precision and recall in one number. It uses harmonic mean:

`F1 = 2 × (precision × recall) / (precision + recall)`

Why harmonic mean instead of plain average? Important "why" question. Difference between memorizing formula and understanding it.

Suppose model has precision 100% and recall 1%. Arithmetic mean is (1.0 + 0.01) / 2 = 50.5%. Sounds okay. But model catches 1% of positives — basically broken. Harmonic mean gives 2 × (1.0 × 0.01) / (1.0 + 0.01) = 0.0198, about 2%. That number screams something is wrong. Harmonic mean stays bounded by smaller value — strong side cannot hide disaster on weak side.

Our fraud model: F1 = 2 × (0.63 × 0.85) / (0.63 + 0.85) = **0.72**. Decent, not great. 63% precision drags score down.

<figure class="dg">
<svg viewBox="0 0 480 228" role="img" aria-label="Bars comparing plain average and F1. With precision 100 percent and recall 1 percent, the average is 50.5 percent but F1 is about 2 percent. For the fraud model, the average is 74 percent and F1 is 72 percent."><title>Bars comparing plain average and F1. With precision 100 percent and recall 1 percent, the average is 50.5 percent but F1 is about 2 percent. For the fraud model, the average is 74 percent and F1 is 72 percent.</title><desc>The plain average hides a broken recall; the harmonic mean stays near the smaller value.</desc>
<text class="h" x="20" y="22">P = 100%, R = 1%</text>
<text class="s" x="20" y="50">average</text>
<rect class="bxw" x="110" y="36" width="141.4" height="22" rx="2"/>
<text class="s wa" x="257.4" y="52">50.5%</text>
<text class="s" x="20" y="82">F1</text>
<rect class="bxo" x="110" y="68" width="5.6" height="22" rx="2"/>
<text class="s ok" x="121.6" y="84">≈2%: honest</text>
<text class="h" x="20" y="124">Fraud model: P = 63%, R = 85%</text>
<text class="s" x="20" y="152">average</text>
<rect class="bx" x="110" y="138" width="207.2" height="22" rx="2"/>
<text class="s" x="323.2" y="154">74%</text>
<text class="s" x="20" y="184">F1</text>
<rect class="bxo" x="110" y="170" width="201.6" height="22" rx="2"/>
<text class="s ok" x="317.6" y="186">0.72</text>
<text class="s mono m" x="20" y="220">F1 = 2PR / (P + R)</text>
</svg>
<figcaption>The plain average hides a broken recall; the harmonic mean stays near the smaller value.</figcaption>
</figure>

Now, F1 treats precision and recall as equally important. Real problems often do not. Cancer screening should lean toward recall — missing tumor is worse than extra biopsy. Spam filter should lean toward precision — losing real email is worse than letting some spam through. For those cases, use **F-beta**:

`F_β = (1 + β²) × (P × R) / (β² × P + R)`

β controls lean. β = 2 makes recall twice as important as precision — useful for fraud detection and medical screening. β = 0.5 makes precision twice as important — useful for spam filters and content moderation. F1 is F-beta with β = 1. Think of β² as ratio of how much you value recall relative to precision.

F1 limitation — and F-beta limitation — is simple: they ignore true negatives completely. They do not care how well model classifies majority class. For most imbalanced problems, fine — you already know model can identify legitimate transactions. But story can still be incomplete. That gap motivates next metric.

## Threshold Selection — The Dial You Actually Turn

Back to smoke detector. Most classifiers output continuous score, and threshold turns score into decision. Default threshold in many libraries is 0.5. Blunt truth: 0.5 is arbitrary, and almost never optimal.

In fraud detector, model gives each transaction suspicion score between 0 and 1. At threshold 0.5, anything above 50% suspicion gets flagged. But costs are asymmetric: missed fraud costs $5,000 in chargebacks, false alarm maybe $50 in analyst time. If misses cost 100× more than false alarms, why split threshold down middle?

Drop threshold to 0.2 — flag anything with 20%+ suspicion. You catch more fraud (recall up). You also trigger more false alarms (precision down). But total dollar cost may drop hard, because each caught fraud saves $5,000 while each extra false alarm costs $50. Right threshold is where total business cost is minimized. If you can price false positives and false negatives, compute it directly: `total_cost = cost_FN × FN + cost_FP × FP`. Sweep thresholds. Pick smallest `total_cost`. That is dial setting smoke detector actually needs.

```python
from sklearn.metrics import precision_recall_curve
import numpy as np
# Example: model outputs suspicion scores for 500 transactions
y_true = np.array([0]*475 + [1]*25)          # 5% fraud rate
y_scores = np.random.rand(500)               # replace with your model's scores

# Find the threshold that gives at least 90% recall
precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
idx = np.where(recalls >= 0.90)[0][-1]
print(f"For 90% recall: threshold = {thresholds[idx]:.3f}, "
      f"precision = {precisions[idx]:.3f}")
```

This feels obvious once said aloud. Still, I have seen production systems sit on default 0.5 for years because nobody asked what mistakes actually cost.

## ROC-AUC — Ranking Quality Across All Thresholds

Threshold selection gives best setting for one cost structure. But sometimes you want compare two models before choosing threshold. You want say "model A beats model B, no matter where dial sits." That is ROC curve.

**ROC curve** (Receiver Operating Characteristic — WWII radar relic) plots True Positive Rate (recall) on y-axis against False Positive Rate on x-axis at every threshold. Perfect model hugs top-left corner — perfect recall, zero false positives. Coin-flip model traces diagonal from bottom-left to top-right.

**AUC** (Area Under ROC Curve) compresses whole curve into one number between 0 and 1. Concrete reading: pick one random fraud and one random legitimate transaction. AUC is probability model gives higher suspicion score to fraud. AUC = 0.5 means model cannot separate them — coin flip. AUC = 0.85 means 85% of time random fraud scores above random legitimate transaction.

```python
from sklearn.metrics import roc_auc_score

np.random.seed(42)
y_true = np.array([1]*100 + [0]*9900)
scores_fraud = np.random.beta(5, 2, size=100)
scores_legit = np.random.beta(1.5, 5, size=9900)
y_scores = np.concatenate([scores_fraud, scores_legit])
auc = roc_auc_score(y_true, y_scores)
print(f"AUC: {auc:.3f}")  # ~ 0.96
```

ROC-AUC is standard for model comparison when classes are reasonably balanced. Catch: on heavily imbalanced data, ROC-AUC can look dangerously optimistic.

False Positive Rate is FP / (FP + TN). With 99,000 legitimate transactions, even 500 false positives gives FPR of only 0.5%. Curve looks beautiful. But 500 false alarms can bury operations team. ROC-AUC misses this because denominator is stuffed with true negatives. Curve smiles while team drowns.

## PR-AUC — When Positives Are Rare

**Precision-Recall curve** fixes that by ignoring true negatives entirely. It plots precision on y-axis against recall on x-axis at every threshold. When positive class is rare — fraud, medical diagnosis, anomaly detection — PR curve tells honest story ROC curve sugar-coats.

Key difference. Random model gets ROC baseline 0.5. PR baseline is positive-class prevalence — 1% in fraud case. So even small lifts above 1% show up and matter on PR curve, while same gains disappear into noise on ROC curve. When positives are rare, PR curve is right magnifying glass.

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="Two curve sketches. ROC plots true positive rate against false positive rate, with a random baseline on the diagonal at AUC 0.5. PR plots precision against recall, with a random baseline flat at the positive rate, 1 percent for fraud."><title>Two curve sketches. ROC plots true positive rate against false positive rate, with a random baseline on the diagonal at AUC 0.5. PR plots precision against recall, with a random baseline flat at the positive rate, 1 percent for fraud.</title><desc>ROC compares against a 0.5 diagonal; PR compares against the positive rate, so rare-class gains stay visible.</desc>
<text class="h" x="30" y="22">ROC</text>
<line class="ln" x1="50" y1="40" x2="50" y2="220"/>
<line class="ln" x1="50" y1="220" x2="230" y2="220"/>
<text class="h" x="270" y="22">Precision-Recall</text>
<line class="ln" x1="290" y1="40" x2="290" y2="220"/>
<line class="ln" x1="290" y1="220" x2="470" y2="220"/>
<line class="gr dash" x1="50" y1="220" x2="230" y2="40"/>
<path class="la" d="M50,220 C56,110 100,58 230,42"/>
<text class="s m" x="150" y="150">random: 0.5</text>
<text class="s m" x="140" y="240" text-anchor="middle">FPR</text>
<text class="s m" x="44" y="52" text-anchor="end">TPR</text>
<line class="gr dash" x1="290" y1="218" x2="470" y2="218"/>
<path class="la" d="M290,50 C360,56 400,90 430,140 C445,170 460,200 470,212"/>
<text class="s m" x="300" y="206">random: 1%</text>
<text class="s m" x="380" y="240" text-anchor="middle">recall</text>
<text class="s m" x="286" y="52" text-anchor="end">P</text>
<text class="s m" x="20" y="266">PR ignores TN, so it shows the false alarms</text>
</svg>
<figcaption>ROC compares against a 0.5 diagonal; PR compares against the positive rate, so rare-class gains stay visible.</figcaption>
</figure>

**Average Precision (AP)** summarizes PR curve as one number — weighted mean of precision at each threshold, weighted by change in recall. Use it when positive class is what you care about and it is outnumbered.

My rough heuristic: if class ratio is worse than 1:10, I check PR-AUC first and ROC-AUC second. Worse than 1:100, I often skip ROC-AUC entirely.

## Log Loss — Punishing Overconfidence

Everything so far scores hard decisions — flag or not, rank right or not. But most models output probabilities, and sometimes probability quality itself matters more than resulting decision.

**Log loss** (cross-entropy) scores predicted probabilities directly:

`log_loss = -(1/N) × Σ[y·log(p) + (1-y)·log(1-p)]`

Intuition comes from information theory. Log loss measures *surprise*. If model says "99% chance legitimate" and transaction is fraud, model is maximally surprised, and log loss hits hard. Math: if model gives probability 0.01 to true class, penalty is -log(0.01) ≈ 4.6. If it gives 0.5, penalty is -log(0.5) ≈ 0.69. If it gives 0.99 and is correct, penalty is -log(0.99) ≈ 0.01.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Curve of penalty minus log p against the probability p given to the true class. At p 0.01 the penalty is 4.6, at 0.5 it is 0.69, and at 0.99 it is 0.01."><title>Curve of penalty minus log p against the probability p given to the true class. At p 0.01 the penalty is 4.6, at 0.5 it is 0.69, and at 0.99 it is 0.01.</title><desc>Confidently wrong costs 4.6; unsure costs 0.69; confidently right costs almost nothing.</desc>
<line class="ln" x1="60" y1="26" x2="60" y2="214"/>
<line class="ln" x1="60" y1="214" x2="450" y2="214"/>
<text class="s m" x="54" y="218" text-anchor="end">0</text>
<text class="s m" x="54" y="182" text-anchor="end">1</text>
<text class="s m" x="54" y="146" text-anchor="end">2</text>
<text class="s m" x="54" y="110" text-anchor="end">3</text>
<text class="s m" x="54" y="74" text-anchor="end">4</text>
<text class="s m" x="54" y="38" text-anchor="end">5</text>
<path class="la" d="M62.5,32.7 L64.4,53.2 L66.3,66.2 L68.2,75.7 L70.1,83.3 L72.0,89.5 L73.9,94.8 L75.7,99.4 L77.6,103.5 L79.5,107.2 L81.4,110.5 L83.3,113.6 L85.2,116.4 L87.1,119.0 L89.0,121.4 L90.9,123.7 L92.8,125.8 L94.7,127.9 L96.6,129.8 L98.5,131.6 L100.4,133.3 L102.3,135.0 L104.2,136.6 L106.1,138.1 L108.0,139.5 L109.9,140.9 L111.8,142.3 L113.7,143.6 L115.6,144.8 L117.5,146.0 L119.4,147.2 L121.3,148.3 L123.2,149.4 L125.1,150.5 L127.0,151.5 L128.9,152.5 L130.8,153.5 L132.7,154.4 L134.6,155.4 L136.5,156.3 L138.4,157.2 L140.3,158.0 L142.1,158.9 L144.0,159.7 L145.9,160.5 L147.8,161.3 L149.7,162.0 L151.6,162.8 L153.5,163.5 L155.4,164.3 L157.3,165.0 L159.2,165.7 L161.1,166.3 L163.0,167.0 L164.9,167.7 L166.8,168.3 L168.7,168.9 L170.6,169.6 L172.5,170.2 L174.4,170.8 L176.3,171.4 L178.2,172.0 L180.1,172.5 L182.0,173.1 L183.9,173.7 L185.8,174.2 L187.7,174.7 L189.6,175.3 L191.5,175.8 L193.4,176.3 L195.3,176.8 L197.2,177.3 L199.1,177.8 L201.0,178.3 L202.9,178.8 L204.8,179.3 L206.7,179.7 L208.5,180.2 L210.4,180.6 L212.3,181.1 L214.2,181.5 L216.1,182.0 L218.0,182.4 L219.9,182.8 L221.8,183.3 L223.7,183.7 L225.6,184.1 L227.5,184.5 L229.4,184.9 L231.3,185.3 L233.2,185.7 L235.1,186.1 L237.0,186.5 L238.9,186.9 L240.8,187.3 L242.7,187.6 L244.6,188.0 L246.5,188.4 L248.4,188.7 L250.3,189.1 L252.2,189.5 L254.1,189.8 L256.0,190.2 L257.9,190.5 L259.8,190.9 L261.7,191.2 L263.6,191.5 L265.5,191.9 L267.4,192.2 L269.3,192.5 L271.2,192.8 L273.1,193.2 L274.9,193.5 L276.8,193.8 L278.7,194.1 L280.6,194.4 L282.5,194.7 L284.4,195.0 L286.3,195.3 L288.2,195.6 L290.1,195.9 L292.0,196.2 L293.9,196.5 L295.8,196.8 L297.7,197.1 L299.6,197.4 L301.5,197.7 L303.4,198.0 L305.3,198.2 L307.2,198.5 L309.1,198.8 L311.0,199.1 L312.9,199.3 L314.8,199.6 L316.7,199.9 L318.6,200.1 L320.5,200.4 L322.4,200.7 L324.3,200.9 L326.2,201.2 L328.1,201.4 L330.0,201.7 L331.9,201.9 L333.8,202.2 L335.7,202.4 L337.6,202.7 L339.5,202.9 L341.3,203.2 L343.2,203.4 L345.1,203.7 L347.0,203.9 L348.9,204.1 L350.8,204.4 L352.7,204.6 L354.6,204.8 L356.5,205.1 L358.4,205.3 L360.3,205.5 L362.2,205.8 L364.1,206.0 L366.0,206.2 L367.9,206.4 L369.8,206.6 L371.7,206.9 L373.6,207.1 L375.5,207.3 L377.4,207.5 L379.3,207.7 L381.2,207.9 L383.1,208.2 L385.0,208.4 L386.9,208.6 L388.8,208.8 L390.7,209.0 L392.6,209.2 L394.5,209.4 L396.4,209.6 L398.3,209.8 L400.2,210.0 L402.1,210.2 L404.0,210.4 L405.9,210.6 L407.7,210.8 L409.6,211.0 L411.5,211.2 L413.4,211.4 L415.3,211.6 L417.2,211.8 L419.1,212.0 L421.0,212.2 L422.9,212.3 L424.8,212.5 L426.7,212.7 L428.6,212.9 L430.5,213.1 L432.4,213.3 L434.3,213.5 L436.2,213.6 L438.1,213.8 L440.0,214.0"/>
<circle class="fw" cx="63.8" cy="48.2" r="4.5"/>
<text class="s wa" x="73.8" y="52.2139">p = 0.01 → 4.6</text>
<circle class="fa" cx="250.0" cy="189.0" r="4.5"/>
<text class="s" x="260" y="179.047">p = 0.5 → 0.69</text>
<circle class="fo" cx="436.2" cy="213.6" r="4.5"/>
<text class="s ok" x="436.2" y="193.638" text-anchor="end">p = 0.99 → 0.01</text>
<text class="s m" x="440" y="234" text-anchor="middle">1</text>
<text class="s m" x="60" y="234" text-anchor="middle">0</text>
<text class="s m" x="250" y="254" text-anchor="middle">p given to the true class</text>
<text class="s m" x="20" y="18">penalty −log(p)</text>
</svg>
<figcaption>Confidently wrong costs 4.6; unsure costs 0.69; confidently right costs almost nothing.</figcaption>
</figure>

That asymmetry is point. Confidently wrong is catastrophically expensive. Confidently right is almost free. Uncertain sits in middle. This makes log loss a **proper scoring rule** — model minimizes expected loss by reporting true beliefs. No gaming trick. Best move is honest uncertainty.

Log loss points to deeper question coming next: do model probability outputs mean what they claim to mean?

## MCC — The Metric That's Hard to Game

I ignored **Matthews Correlation Coefficient** for years. F1 felt enough. Then I read Chicco & Jurman (2020), which makes strong case that MCC is most reliable single metric for binary classification on imbalanced data. Now I use it. Reason:

`MCC = (TP×TN − FP×FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))`

MCC ranges from −1 (every prediction wrong) through 0 (random-level) to +1 (perfect). Critical difference from F1: MCC uses all four confusion-matrix cells. F1 ignores true negatives. So model that predicts all negatives gets F1 = 0 and MCC = 0 — useless for positive class, useless overall. But consider model that over-flags positives to inflate recall. F1 may still look decent. MCC drops because FP×FN grows in numerator, pulling score down. MCC treats both classes symmetrically. High MCC is hard without doing well on positives *and* negatives.

If you can report only one number for imbalanced binary problem — one number for VP who will not read paragraph — report MCC.

```python
from sklearn.metrics import matthews_corrcoef
print(f"MCC: {matthews_corrcoef(y_true, y_pred):.3f}")
```

## Calibration — When Probabilities Need to Mean Something

ROC-AUC, PR-AUC, and even F1 measure ranking or decision quality. They ask: "Does model score positives above negatives?" Does it make good decisions at this threshold? None ask whether probability outputs are truthful. Model that says "92% chance of fraud" when real probability is 40% can still rank well, but that 92% is a lie.

When does lie matter? When downstream system uses probability value itself. Insurance pricing: premium depends on predicted risk probability. Medical testing: expensive follow-up depends on predicted disease probability. Ad bidding: bid amount is function of predicted click probability. In all those cases, you need **calibration** — when model says "80% likely," it should be right about 80% of time.

Weather forecaster analogy. Well-calibrated forecaster saying "70% chance of rain" should see rain about 70% of those days. If rain comes 95% of time, forecaster is *underconfident*. If rain comes 30% of time, forecaster is *overconfident*. **Reliability diagram** checks this visually: bucket predicted probabilities (0–10%, 10–20%, etc.), then plot average prediction against observed frequency. Perfect calibration sits on diagonal.

If model is not calibrated, two post-hoc fixes are standard. **Platt scaling** fits logistic regression on raw scores — good when miscalibration is roughly sigmoid-shaped, common for SVMs and neural nets. **Isotonic regression** fits more flexible piecewise monotonic function — handles stranger patterns but needs more data to avoid overfitting. Both need held-out calibration set. Neither changes model itself — both wrap output.

We will revisit weather forecaster in production failures. Takeaway now: if you need model probability to be actual probability, not just score, check calibration. Most models out of box are not calibrated.

## Multi-Class Metrics

Everything above was binary — two classes, one confusion matrix. With K classes, you get K×K confusion matrix plus per-class precision, recall, and F1. Then question becomes: how do you roll per-class numbers into one number? Three approaches, each with different politics:

| **Averaging** | **How It Works** | **Use When** |
|---|---|---|
| **Macro** | Compute per class, then unweighted mean | Every class matters equally — even tiny ones |
| **Micro** | Pool TP/FP/FN globally, compute once | Every *sample* matters equally (micro-F1 = accuracy for single-label) |
| **Weighted** | Compute per class, weight by support | Compromise — big classes dominate, small classes still count |

Politics are real. Imagine wildlife camera classifying animals: 10,000 deer, 500 coyotes, 12 mountain lions. Macro says mountain lion class matters as much as deer class — miss all 12 mountain lions and macro F1 collapses even if deer and coyotes are perfect. Micro barely notices missing mountain lions. Weighted sits in middle. Right choice depends on who gets hurt when model is wrong.

```python
from sklearn.metrics import f1_score

y_true_mc = [0, 0, 0, 1, 1, 2, 2, 2, 2, 2]
y_pred_mc = [0, 0, 1, 1, 0, 2, 2, 2, 1, 0]

print(f"Macro F1:    {f1_score(y_true_mc, y_pred_mc, average='macro'):.3f}")
print(f"Micro F1:    {f1_score(y_true_mc, y_pred_mc, average='micro'):.3f}")
print(f"Weighted F1: {f1_score(y_true_mc, y_pred_mc, average='weighted'):.3f}")
```

## The Regression Scoreboard

Classification asks "which bucket?" Regression asks "how far off?" Different game, different scoreboard. Extend running scenario: alongside fraud classifier, bank also predicts expected transaction amounts for anomaly detection. When predicted amount is far from actual, that itself can be investigation signal.

### MAE — Mean Absolute Error

`MAE = (1/N) × Σ|y_i − ŷ_i|`

Simplest regression metric. Predict $300, actual $320, error is $20. MAE averages absolute errors across dataset. A $10 miss counts exactly twice a $5 miss — no more, no less. Easy to explain: "on average, predictions miss by $X." MAE is robust to outliers because it does not amplify them — one wild miss is still penalized linearly.

### RMSE — When Big Misses Are Catastrophic

`MSE = (1/N) × Σ(y_i − ŷ_i)²` `RMSE = √MSE`

Squaring errors before averaging does something important: it *disproportionately* punishes large errors. A $100 miss contributes 100× more to MSE than a $10 miss, because 100² / 10² = 100. RMSE takes square root so metric returns to original units — dollars, not dollars-squared — and stays interpretable.

When do you want that disproportionate punishment? When large error is catastrophically bad, not just proportionally bad. Energy demand forecasting: underestimate peak load and grid fails. Insurance pricing: underestimate risk by 10× and lose millions. Structural engineering: enough said. In those domains, one big miss is worse than many small misses, and RMSE reflects that. Use MAE when all errors are equal. Use RMSE when big misses keep you awake.

### R² — Proportion of Variance Explained

`R² = 1 − (SS_res / SS_tot)`

R² asks different question: "How much target variance did model capture?" R² = 1.0 means perfect predictions. R² = 0 means no better than predicting mean every time — zero signal captured. R² &lt; 0 means model is *worse* than mean baseline. That surprises people, but it happens, and it usually signals something fundamentally wrong — bad features, bad model, or preprocessing bug.

Gotcha: R² always rises or stays flat when you add features, even useless random noise. More knobs lets model fit noise a little. **Adjusted R²** penalizes feature count — it drops when new feature does not earn its keep. Comparing models with different feature counts? Use adjusted R².

### MAPE — The Executive Metric

`MAPE = (1/N) × Σ|y_i − ŷ_i| / |y_i| × 100%`

"Our predictions are off by 5% on average." Executives understand that immediately. That is MAPE's superpower. Weak spot: when actual values are near zero, denominator is tiny and MAPE explodes. A $0.50 transaction with $2.00 prediction gives 300% error on one point. Do not use MAPE when data crosses zero or hovers near it.

```python
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, mean_absolute_percentage_error)

y_true_reg = np.array([300, 450, 200, 520, 380])
y_pred_reg = np.array([310, 430, 215, 490, 395])

print(f"MAE:   ${mean_absolute_error(y_true_reg, y_pred_reg):.0f}K")
print(f"RMSE:  ${np.sqrt(mean_squared_error(y_true_reg, y_pred_reg)):.0f}K")
print(f"R²:    {r2_score(y_true_reg, y_pred_reg):.3f}")
print(f"MAPE:  {mean_absolute_percentage_error(y_true_reg, y_pred_reg)*100:.1f}%")
```

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Five transactions with actual and predicted amounts. Errors are 10, 20, 15, 30 and 15, giving MAE 18, RMSE 19.2, R squared 0.971 and MAPE 5.0 percent. The miss of 30 adds 900 of the 1850 squared total."><title>Five transactions with actual and predicted amounts. Errors are 10, 20, 15, 30 and 15, giving MAE 18, RMSE 19.2, R squared 0.971 and MAPE 5.0 percent. The miss of 30 adds 900 of the 1850 squared total.</title><desc>Squaring makes the one 30 miss carry about half of the squared error, so RMSE sits above MAE.</desc>
<line class="ln" x1="60" y1="30" x2="60" y2="214"/>
<line class="ln" x1="60" y1="214" x2="300" y2="214"/>
<text class="s m" x="54" y="208" text-anchor="end">200</text>
<line class="gr" x1="60" y1="204" x2="300" y2="204"/>
<text class="s m" x="54" y="158" text-anchor="end">300</text>
<line class="gr" x1="60" y1="154" x2="300" y2="154"/>
<text class="s m" x="54" y="108" text-anchor="end">400</text>
<line class="gr" x1="60" y1="104" x2="300" y2="104"/>
<text class="s m" x="54" y="58" text-anchor="end">500</text>
<line class="gr" x1="60" y1="54" x2="300" y2="54"/>
<line class="lw" x1="90" y1="154" x2="90" y2="149"/>
<circle class="fa" cx="90" cy="154.0" r="5"/>
<circle class="ln" cx="90" cy="149.0" r="5"/>
<text class="s wa" x="98" y="155.5">10</text>
<line class="lw" x1="140" y1="79" x2="140" y2="89"/>
<circle class="fa" cx="140" cy="79.0" r="5"/>
<circle class="ln" cx="140" cy="89.0" r="5"/>
<text class="s wa" x="148" y="88">20</text>
<line class="lw" x1="190" y1="204" x2="190" y2="196.5"/>
<circle class="fa" cx="190" cy="204.0" r="5"/>
<circle class="ln" cx="190" cy="196.5" r="5"/>
<text class="s wa" x="198" y="204.25">15</text>
<line class="lw" x1="240" y1="44" x2="240" y2="59"/>
<circle class="fa" cx="240" cy="44.0" r="5"/>
<circle class="ln" cx="240" cy="59.0" r="5"/>
<text class="s wa" x="248" y="55.5">30</text>
<line class="lw" x1="290" y1="114" x2="290" y2="106.5"/>
<circle class="fa" cx="290" cy="114.0" r="5"/>
<circle class="ln" cx="290" cy="106.5" r="5"/>
<text class="s wa" x="298" y="114.25">15</text>
<rect class="bx" x="320" y="40" width="140" height="130" rx="5"/>
<text class="s mono" x="336" y="76">MAE  = 18</text>
<text class="s mono" x="336" y="98">RMSE = 19.2</text>
<text class="s mono" x="336" y="120">R²   = 0.971</text>
<text class="s mono" x="336" y="142">MAPE = 5.0%</text>
<text class="s m" x="20" y="236">dot: actual · ring: predicted · number: miss</text>
<text class="s wa" x="20" y="262">the 30 miss adds 900 of the 1850 squared total</text>
</svg>
<figcaption>Squaring makes the one 30 miss carry about half of the squared error, so RMSE sits above MAE.</figcaption>
</figure>

## Ranking Metrics — When Order Is Everything

Not everything is classification or regression. Search engines, recommendation systems, and ad platforms care about *order* — did best results appear near top? If right answer is buried on page three, you feel exactly what ranking metrics try to measure.

Back to bank scenario. Transaction monitoring dashboard shows ranked list of suspicious transactions, most suspicious first. Analyst maybe has time to inspect 10 per day. Ranking metric asks: are real frauds concentrated near top, where analyst will actually see them?

**MRR (Mean Reciprocal Rank)** asks: where does first real fraud appear? Position 1 gives score 1. Position 3 gives 1/3. Position 10 gives 1/10. Average across queries for MRR. Good when there is one clear target — navigational search, question-answering. Limitation: it ignores everything after first hit. If positions 2 through 10 are also frauds, MRR does not care.

**MAP (Mean Average Precision)** fixes that by looking at all relevant results and their positions. Each time fraud appears, compute precision at that position, then average those values. This rewards putting all frauds near top and penalizes scattering them through list. MAP uses binary relevance — transaction is fraud or not.

**NDCG (Normalized Discounted Cumulative Gain)** goes further by handling *graded* relevance. Not all frauds are equally severe — $50,000 fraud matters more than $50 fraud. NDCG lets you assign relevance scores (0 = legit, 1 = suspicious, 2 = likely fraud, 3 = confirmed fraud), discounts each result by position with logarithmic discount, and normalizes by ideal ranking. NDCG@10 is industry standard for search quality. Range is 0 to 1, where 1 means perfect ranking.

One-line summary: MRR asks "did you find *the* answer?", MAP asks "did you find all answers and rank them first?", NDCG asks "did you rank best answers highest?"

## The Reference Table

This is table I keep above desk. Not for learning — for choosing.

| **Metric** | **Measures** | **Reach For It When** | **Watch Out** |
|---|---|---|---|
| **Accuracy** | % correct overall | Balanced classes, symmetric costs | 99% trap on imbalanced data |
| **Precision** | % flagged items that are real | False alarms cost a lot | Game by flagging only slam dunks |
| **Recall** | % real positives caught | Misses are dangerous | Hit 100% by flagging everything |
| **F1** | Harmonic mean of P & R | Precision and recall matter equally | Ignores TN; use F-beta for asymmetric costs |
| **ROC-AUC** | Ranking across thresholds | Compare models on balanced data | Too optimistic on heavy imbalance |
| **PR-AUC / AP** | Positive-class ranking quality | Positives are rare | Baseline changes with prevalence |
| **Log Loss** | Probability quality | Calibrated confidence needed | One confident mistake can dominate |
| **MCC** | Overall correlation using all 4 cells | Imbalanced binary; best single metric | Harder to explain to non-technical people |
| **MAE** | Average absolute error | All errors hurt equally | No extra pain for big misses |
| **RMSE** | Root mean squared error | Big errors hurt extra | Sensitive to outliers |
| **R²** | Variance explained | Quick signal-capture check | Always improves with more features — use adjusted |
| **MAPE** | Average % error | Executive reporting | Explodes near zero |
| **MRR** | Position of first relevant result | Single-answer retrieval | Ignores results after first |
| **MAP** | Precision at each relevant hit | Multiple relevant results | Binary relevance only |
| **NDCG** | Discounted gain by position | Graded relevance ranking | Needs relevance labels; cutoff-sensitive |

## When Metrics Go Wrong in Production

Everything above assumes offline metric you optimize is same metric that matters in real world. I wish. Usually false. Learned that hard way.

Economics has sharp line for this: *"When a measure becomes a target, it ceases to be a good measure."* That is Goodhart's Law. It haunts production ML. Optimize recommendation system for click-through rate, and it learns clickbait — engagement up, satisfaction down. Optimize content moderation for precision, and system becomes so conservative harmful content flows freely — precision high, harm high.

Gap between offline metrics and real outcomes appears three ways. First, **distribution shift**: test set is past; production is future; future changes. Second, **feedback loops**: fraud model changes fraudster behavior, which changes next data. Offline PR-AUC was measured on yesterday's fraudsters, not tomorrow's. Third, **proxy misalignment**: metric you can measure (predicted probability, F1 on history) is proxy for thing you actually care about (dollars saved, lives improved, user trust). Proxy can diverge.

Remember weather forecaster. Well-calibrated probabilities can still be useless for actual decision, because training metric is not decision-maker's metric.

Practical defense is layered. Use offline metrics as first filter — cheap and fast. Use A/B tests to measure real user outcomes. Monitor **guardrail metrics** beside primary metric: if click-through rate rises but session length falls, something is wrong. When offline and online metrics disagree — and they will — trust online metrics. Lab is not field.

> **⚠️ Common Mistake**
>
> Do not optimize easiest metric. Optimize metric tied to business objective. Model with 0.95 AUC and model with 0.90 AUC can create very different business impact depending on operating point. Metric that matters is one that hurts when wrong. Start with cost. Work backward to number.

## Recall
1. Why can a fraud model with 99% accuracy be useless?
2. Why does F1 use the harmonic mean instead of the plain average?
3. When is PR-AUC better than ROC-AUC?
4. What is Goodhart's Law, and how does it show up in production ML?

<details><summary>Answers</summary>

1. With a 1% fraud rate, a model that always predicts "not fraud" gets 99% accuracy and catches zero fraud. Accuracy gives equal credit to every correct prediction, so the majority class drowns everything.
2. The harmonic mean stays bounded by the smaller value, so a strong precision cannot hide a disastrous recall (or the other way round).
3. When the positive class is rare. ROC-AUC's false positive rate has a denominator stuffed with true negatives, so it looks optimistic; PR-AUC ignores true negatives and its baseline is the positive-class prevalence.
4. "When a measure becomes a target, it ceases to be a good measure." Example: optimizing click-through rate teaches the model clickbait, so engagement goes up while satisfaction goes down.

</details>

## Related on BackpropBytes
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [050 — The Log-Sum-Exp Trick](../topics/050-the-log-sum-exp-trick.html)
- [04 Classical Machine Learning · Full syllabus](../syllabus/04-classical-machine-learning.html)
