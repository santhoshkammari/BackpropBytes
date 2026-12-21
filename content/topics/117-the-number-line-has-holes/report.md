# 117 — The Number Line Has Holes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The number line is not continuous: the representable numbers are spaced by ULPs that grow logarithmically with magnitude. The gap between 1 and the next representable number is epsilon_mach = β^(1-p); for binary double precision that is 2^{-52} ≈ 2.22×10^{-16}. Rounding to nearest bounds the relative error by half the gap — the critical convention distinction between the full-gap and the half-gap definitions. The gap is not constant: around 1.0 float32 next is +1.0000001, around 10,000,000 next is +8 — so relative precision is constant, absolute precision is not, and you cannot measure tiny changes in large values. Near zero ULPs are tiny, far from zero ULPs become huge. The edge cases: subnormals have fewer significant digits than normals, so rounding near zero is not exact; the underflow level (UFL) is the smallest normal number. IEEE-754 offers four rounding modes: round-to-nearest-even (the preferred default), round-toward-zero, round-up, round-down. The consequence: 1 + 1e-8 == 1 in float32 because the difference is invisible under the local ULP. Conclusion: the number line has holes everywhere, and the hole size varies with magnitude.

<figure class="dg">
<svg viewBox="0 0 460 200" role="img" aria-label="A toy float with 2 fraction bits has 4 numbers in each range from 1 to 2, 2 to 4 and 4 to 8. The gap doubles from 0.25 to 0.5 to 1, but gap divided by value stays the same."><title>A toy float with 2 fraction bits has 4 numbers in each range from 1 to 2, 2 to 4 and 4 to 8. The gap doubles from 0.25 to 0.5 to 1, but gap divided by value stays the same.</title><desc>The gap doubles each time the number doubles, so the gap compared to the number stays the same: that ratio is machine epsilon.</desc>
<text class="h" x="20" y="24">Toy float: 2 fraction bits</text>
<text class="s m" x="20" y="44">gap between neighbours</text>
<path class="la" d="M31,76 V68 H86 V76"/><text class="s ac" x="58" y="62" text-anchor="middle">0.25</text>
<path class="la" d="M89,76 V68 H200 V76"/><text class="s ac" x="144" y="62" text-anchor="middle">gap 0.5</text>
<path class="la" d="M203,76 V68 H429 V76"/><text class="s ac" x="316" y="62" text-anchor="middle">gap 1</text>
<path class="ln" d="M20,90 H440"/>
<circle class="fa" cx="30" cy="90" r="4"/><circle class="fa" cx="44.3" cy="90" r="4"/><circle class="fa" cx="58.6" cy="90" r="4"/><circle class="fa" cx="72.9" cy="90" r="4"/>
<circle class="fa" cx="87.1" cy="90" r="4"/><circle class="fa" cx="115.7" cy="90" r="4"/><circle class="fa" cx="144.3" cy="90" r="4"/><circle class="fa" cx="172.9" cy="90" r="4"/>
<circle class="fa" cx="201.4" cy="90" r="4"/><circle class="fa" cx="258.6" cy="90" r="4"/><circle class="fa" cx="315.7" cy="90" r="4"/><circle class="fa" cx="372.9" cy="90" r="4"/>
<circle class="fa" cx="430" cy="90" r="4"/>
<text x="30" y="114" text-anchor="middle">1</text><text x="87" y="114" text-anchor="middle">2</text><text class="s m" x="144" y="114" text-anchor="middle">3</text>
<text x="201" y="114" text-anchor="middle">4</text><text class="s m" x="259" y="114" text-anchor="middle">5</text><text class="s m" x="316" y="114" text-anchor="middle">6</text><text class="s m" x="373" y="114" text-anchor="middle">7</text><text x="430" y="114" text-anchor="middle">8</text>
<text class="s mono" x="20" y="146">gap ÷ range start: 0.25/1 = 0.5/2 = 1/4</text>
<text class="s" x="20" y="166">the relative gap is the same in every range: ε</text>
<text class="s ok" x="20" y="188">float32: 23 fraction bits, ε = 2⁻²³ ≈ 1.19e-7</text>
</svg>
<figcaption>The gap doubles each time the number doubles, so the gap compared to the number stays the same: that ratio is machine epsilon.</figcaption>
</figure>

## Deep reads

### Source 1: MathWorld — machine epsilon as the gap between 1 and the next representable number
**URL:** https://mathworld.wolfram.com/MachineEpsilon.html
**Author:** Eric Weisstein, Wolfram MathWorld
- "Machine epsilon is the gap between 1 and the next larger representable floating-point number in a given format. For a format with base β and p significant base-β digits, including the leading digit, it is epsilon_mach = β^(1-p)."
- "For binary double precision, β=2 and p=53, giving epsilon_mach = 2^(-52), approximately 2.22×10^(-16)."
- "Machine epsilon measures the spacing of floating-point numbers near 1, not the smallest positive representable number."
- "With rounding to nearest, half this value bounds the relative rounding error for numbers in the normal range."
- "Some numerical-analysis references use 'machine epsilon' for this half-sized bound instead, so the convention must be checked when comparing formulas."

<figure class="dg">
<svg viewBox="0 0 460 200" role="img" aria-label="Zoom on float32 between 1 and 1 plus epsilon. The value 1 plus 1e-8 lies below the halfway point, so it rounds back to 1. The largest rounding error is half the gap."><title>Zoom on float32 between 1 and 1 plus epsilon. The value 1 plus 1e-8 lies below the halfway point, so it rounds back to 1. The largest rounding error is half the gap.</title><desc>1 + 1e-8 falls inside the first half of the gap, so float32 stores it as 1: rounding to nearest can be off by at most half the gap.</desc>
<defs><marker id="d126a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Zoom: float32 from 1 to the next number</text>
<text class="s wa" x="89" y="58" text-anchor="middle">1 + 1e-8</text>
<path class="lw dash" d="M89,64 V92"/>
<text class="s m" x="230" y="76" text-anchor="middle">halfway</text>
<path class="ln dash" d="M230,84 V116"/>
<path class="ln" d="M40,100 H420"/>
<circle class="fa" cx="60" cy="100" r="5"/><circle class="fa" cx="400" cy="100" r="5"/>
<circle class="fw" cx="89" cy="100" r="3.5"/>
<path class="lw" d="M88,106 Q76,120 64,107" marker-end="url(#d126a)"/>
<text x="60" y="128" text-anchor="middle">1</text><text x="400" y="128" text-anchor="middle">1 + ε</text>
<path class="lo" d="M62,140 V146 H227 V140"/><text class="s ok" x="145" y="164" text-anchor="middle">rounds to 1</text>
<path class="la" d="M233,140 V146 H398 V140"/><text class="s ac" x="315" y="164" text-anchor="middle">rounds to 1 + ε</text>
<text class="s m" x="20" y="190">ε = 1.19e-7; worst rounding error = ε/2 = 5.96e-8</text>
</svg>
<figcaption>1 + 1e-8 falls inside the first half of the gap, so float32 stores it as 1: rounding to nearest can be off by at most half the gap.</figcaption>
</figure>

### Source 2: receiptroller — ULPs, logarithmic spacing, the growing gap
**URL:** https://receiptroller.co/en/technotes/p/machine-epsilon-rounding-ulps-explained
**Author:** Sho Shimoda
- "In floating-point arithmetic, not every number you write is a number the machine can store. Between any two representable values, there is a gap—sometimes tiny, sometimes enormous."
- "A ULP (Unit in the Last Place) is the distance between two adjacent representable floating-point numbers. For a given value x, 1 ULP(x) = spacing between x and the next representable number."
- "Floating-point numbers are logarithmically spaced—the larger the value, the more widely spaced the representable numbers. For example, around 1.0 (float32): 1.0000000, 1.0000001 (next representable number). Around 10,000,000: 10000000, 10000008 (next representable number)."
- "You cannot measure tiny changes in large values. Relative precision stays constant; absolute precision does not."
- "Near zero, ULPs are tiny. Far away from zero, ULPs become huge."
- "This is how gradient updates vanish. It's how optimizers stall."

<figure class="dg">
<svg viewBox="0 0 460 184" role="img" aria-label="Measured float32 gaps: next to 1 the gap is 1.19e-7, next to 10,000 it is 9.77e-4, next to 10,000,000 it is 1, next to 100,000,000 it is 8."><title>Measured float32 gaps: next to 1 the gap is 1.19e-7, next to 10,000 it is 9.77e-4, next to 10,000,000 it is 1, next to 100,000,000 it is 8.</title><desc>Gaps measured with NumPy: the gap grows in step with x, so near 10,000,000 it is 1 and only near 100,000,000 does it reach 8.</desc>
<text class="h" x="20" y="22">float32: the next number after x</text>
<text class="s m" x="20" y="46">x</text><text class="s m" x="128" y="46">next float32</text><text class="s m" x="250" y="46">gap (log scale)</text>
<text class="s mono" x="20" y="74">1</text><text class="s mono" x="128" y="74">1.00000012</text>
<rect class="bxa" x="250" y="63" width="19" height="14"/><text class="s mono" x="276" y="74">1.19e-7</text>
<text class="s mono" x="20" y="104">10,000</text><text class="s mono" x="128" y="104">10,000.00098</text>
<rect class="bxa" x="250" y="93" width="90" height="14"/><text class="s mono" x="347" y="104">9.77e-4</text>
<text class="s mono" x="20" y="134">10,000,000</text><text class="s mono" x="128" y="134">10,000,001</text>
<rect class="bxa" x="250" y="123" width="144" height="14"/><text class="s mono" x="401" y="134">1</text>
<text class="s mono" x="20" y="164">100,000,000</text><text class="s mono" x="128" y="164">100,000,008</text>
<rect class="bxa" x="250" y="153" width="160" height="14"/><text class="s mono" x="417" y="164">8</text>
</svg>
<figcaption>Gaps measured with NumPy: the gap grows in step with x, so near 10,000,000 it is 1 and only near 100,000,000 does it reach 8.</figcaption>
</figure>

### Source 3: CS 357 UIUC — not all reals store exactly, rounding modes, subnormals
**URL:** https://courses.grainger.illinois.edu/cs357/fa2019/references/ref-1-fp
**Author:** CS 357, University of Illinois
- "Not all real numbers can be stored exactly as floating point numbers. These numbers are rounded to a nearby floating point number, resulting in roundoff-error."
- "IEEE-754 doesn't specify exactly how to round floating point numbers, but there are several different options: round to the next nearest floating point number (preferred), round towards zero, round up, round down."
- "A normal number is defined as a floating-point number with a 1 at the start of the significand. Thus, the smallest normal number in double precision is 1.000... · 2^{-1022}. The smallest representable normal number is called the underflow level, or UFL."
- "These numbers are known as subnormal, and are stored with all zeros in the exponent. Technically, zero is also a subnormal number. It is important to note that subnormal numbers do not have as many significant digits as normal numbers."

## The single fact

The number line has holes: ULPs grow logarithmically, 1 ULP near 1.0 float32 is +1e-7 while near 10,000,000 it is +8.

## Source list

1. `mathworld-eps.md` — epsilon as the gap, β^(1-p), half-gap convention, beta=2, p=53
2. `receiptroller-ulps.md` — ULPs, logarithmic spacing, growing gap, the resolution at magnitude
3. `cs357-round.md` — roundoff error, rounding modes, subnormals with fewer digits, the UFL floor
