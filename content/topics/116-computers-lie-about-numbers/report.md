# 116 — Computers Lie About Numbers

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Computers lie about numbers because float representation is approximate. 0.1 in binary is the infinitely repeating 0.00011001100110011..., so it stores the closest representable value. IEEE-754 layout: single-precision is 1-bit sign, 8-bit exponent biased +127, 23-bit fraction, epsilon_m = 2^{-23}; double-precision is 1-bit sign, 11-bit exponent biased +1023, 52-bit fraction, epsilon_m = 2^{-52}. Two conventions of epsilon: the full gap (distance from 1 to the next representable number) and the half-gap bound (the maximum relative error for round-to-nearest). Rounding is round-to-nearest-even, which reduces bias. The precision table: float32 ≈ 7 digits of precision, float64 ≈ 16 digits of precision. The canonical lie: 0.1 + 0.2 = 0.30000000000000004, so `a + b === c` is false — not a bug, the representation. The bound: |x − fl(x)|/|x| ≤ ε_m. Conclusion: equality checks on floats are wrong; compare with a tolerance; the lie is a feature of the representation.

<figure class="dg">
<svg viewBox="0 0 420 208" role="img" aria-label="Bit layout. float32: 1 sign bit, 8 exponent bits with bias 127, 23 fraction bits; epsilon 2 to the minus 23, about 7 digits. float64: 1 sign bit, 11 exponent bits with bias 1023, 52 fraction bits; epsilon 2 to the minus 52, about 16 digits."><title>Bit layout. float32: 1 sign bit, 8 exponent bits with bias 127, 23 fraction bits; epsilon 2 to the minus 23, about 7 digits. float64: 1 sign bit, 11 exponent bits with bias 1023, 52 fraction bits; epsilon 2 to the minus 52, about 16 digits.</title><desc>More fraction bits mean a smaller epsilon and more correct digits: 23 bits give about 7, 52 bits about 16.</desc>
<text class="h" x="20" y="22">IEEE-754 bit layout</text>
<text class="s" x="30" y="46">float32 (single): 32 bits</text>
<rect class="bx" x="30" y="54" width="16" height="30"/>
<text class="s mono m" x="38" y="73.32" text-anchor="middle">s</text>
<rect class="bxa" x="46" y="54" width="88.7742" height="30"/>
<text class="s mono" x="90.3871" y="73.32" text-anchor="middle">8 exp</text>
<rect class="bxo" x="134.774" y="54" width="255.226" height="30"/>
<text class="s mono" x="262.387" y="73.32" text-anchor="middle">23 fraction</text>
<text class="s m" x="90.3871" y="102" text-anchor="middle">bias 127</text>
<text class="s ac" x="390" y="102" text-anchor="end">ε = 2⁻²³, ≈ 7 digits</text>
<text class="s" x="30" y="132">float64 (double): 64 bits</text>
<rect class="bx" x="30" y="140" width="16" height="30"/>
<text class="s mono m" x="38" y="159.32" text-anchor="middle">s</text>
<rect class="bxa" x="46" y="140" width="60.0635" height="30"/>
<text class="s mono" x="76.0317" y="159.32" text-anchor="middle">11 exp</text>
<rect class="bxo" x="106.063" y="140" width="283.937" height="30"/>
<text class="s mono" x="248.032" y="159.32" text-anchor="middle">52 fraction</text>
<text class="s m" x="76.0317" y="188" text-anchor="middle">bias 1023</text>
<text class="s ac" x="390" y="188" text-anchor="end">ε = 2⁻⁵², ≈ 16 digits</text>
</svg>
<figcaption>More fraction bits mean a smaller epsilon and more correct digits: 23 bits give about 7, 52 bits about 16.</figcaption>
</figure>

## Deep reads

### Source 1: CS 357 UIUC — IEEE-754 machinery, 0.1 repeating, machine epsilon
**URL:** https://courses.grainger.illinois.edu/cs357/fa2019/references/ref-1-fp
**Author:** CS 357, University of Illinois
- "Not all fractions can be represented in binary using a finite number of digits. For example, if you try the above technique on a number like 0.1, you will find that the remaining fraction begins to repeat: 2 · .1 = .2, 2 · .2 = .4, 2 · .4 = .8, 2 · .8 = 1.6, 2 · .6 = 1.2, ... the decimal 0.1 will be represented in binary as the infinitely repeating series (0.00011001100110011...)₂."

<figure class="dg">
<svg viewBox="0 0 400 270" role="img" aria-label="Converting 0.1 to binary by doubling. 0.1 times 2 is 0.2, bit 0. 0.4, bit 0. 0.8, bit 0. 1.6, bit 1, keep 0.6. 1.2, bit 1, keep 0.2. Then 0.2 times 2 again, the same as step 2, so the bits repeat forever: 0.0001100110011 and so on."><title>Converting 0.1 to binary by doubling. 0.1 times 2 is 0.2, bit 0. 0.4, bit 0. 0.8, bit 0. 1.6, bit 1, keep 0.6. 1.2, bit 1, keep 0.2. Then 0.2 times 2 again, the same as step 2, so the bits repeat forever: 0.0001100110011 and so on.</title><desc>Doubling 0.1 comes back to 0.2, so the bits 0011 repeat forever and must be cut off.</desc>
<defs><marker id="d125ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d125bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">0.1 to binary: double, take the bit</text>
<text class="s mono" x="40" y="52">0.1 × 2 = 0.2</text>
<path class="ln" d="M146,48 H178" marker-end="url(#d125ba)"/>
<rect class="bx" x="182" y="35" width="24" height="22"/>
<text class="s mono" x="194" y="50.32" text-anchor="middle">0</text>
<text class="s mono" x="40" y="80">0.2 × 2 = 0.4</text>
<path class="ln" d="M146,76 H178" marker-end="url(#d125ba)"/>
<rect class="bx" x="182" y="63" width="24" height="22"/>
<text class="s mono" x="194" y="78.32" text-anchor="middle">0</text>
<text class="s mono" x="40" y="108">0.4 × 2 = 0.8</text>
<path class="ln" d="M146,104 H178" marker-end="url(#d125ba)"/>
<rect class="bx" x="182" y="91" width="24" height="22"/>
<text class="s mono" x="194" y="106.32" text-anchor="middle">0</text>
<text class="s mono" x="40" y="136">0.8 × 2 = 1.6</text>
<path class="ln" d="M146,132 H178" marker-end="url(#d125ba)"/>
<rect class="bxa" x="182" y="119" width="24" height="22"/>
<text class="s mono" x="194" y="134.32" text-anchor="middle">1</text>
<text class="s mono" x="40" y="164">0.6 × 2 = 1.2</text>
<path class="ln" d="M146,160 H178" marker-end="url(#d125ba)"/>
<rect class="bxa" x="182" y="147" width="24" height="22"/>
<text class="s mono" x="194" y="162.32" text-anchor="middle">1</text>
<text class="s mono" x="40" y="192">0.2 × 2 = 0.4</text>
<path class="ln" d="M146,188 H178" marker-end="url(#d125ba)"/>
<rect class="bx" x="182" y="175" width="24" height="22"/>
<text class="s mono" x="194" y="190.32" text-anchor="middle">0</text>
<path class="lw dash" d="M208,188 H248 V76 H210" marker-end="url(#d125bb)"/>
<text class="s wa" x="256" y="136">same as</text>
<text class="s wa" x="256" y="154">step 2:</text>
<text class="s wa" x="256" y="172">loops</text>
<text class="s mono ac" x="200" y="232" text-anchor="middle">0.1 = 0.000110011…₂</text>
<text class="s m" x="200" y="256" text-anchor="middle">stored value: the closest fit</text>
</svg>
<figcaption>Doubling 0.1 comes back to 0.2, so the bits 0011 repeat forever and must be cut off.</figcaption>
</figure>

- IEEE-754 double: "1-bit sign, 11-bit exponent m, 52-bit fractional part f. The exponent is shifted by 1023. ... the largest possible exponent is 1023, and the smallest possible exponent is −1022."
- Machine epsilon: "ε_m = 2⁻²³ (single), ε_m = 2⁻⁵² (double). Note: There are many definitions of machine epsilon ... We will always use the values from the 'gap' definition above."
- Relative error: "∥x − fl(x)∥ / ∥x∥ ≤ ε_m."
- "Not all real numbers can be stored exactly as floating point numbers. These numbers are rounded to a nearby floating point number, resulting in roundoff-error. IEEE-754 doesn't specify exactly how to round floating point numbers, but there are several different options: round to the next nearest floating point number (preferred), round towards zero, round up, round down."

### Source 2: receiptroller — machine epsilon, ULPs, rounding, float32/float64
**URL:** https://receiptroller.co/en/technotes/p/machine-epsilon-rounding-ulps-explained
**Author:** Sho Shimoda
- "Machine epsilon (often written as ε or eps) is the smallest number you can add to 1.0 such that the result is distinguishable from 1.0 in floating-point arithmetic."
- "For float32: ε ≈ 1.1920929 × 10⁻⁷. For float64: ε ≈ 2.220446049250313 × 10⁻¹⁶. This means float32 has about 7 decimal digits of precision, and float64 has about 16."
- "Why does epsilon matter? Because it defines the limit of meaningful information you can expect from a computation. If an algorithm requires precision beyond ε, it will inevitably fail."
- "Rounding: Because most real numbers cannot be represented exactly, every floating-point operation typically requires a rounding step. IEEE 754 defines several rounding modes, but the default — the most common — is: Round to nearest, ties to even. Pick the representable number that is closest to the true result."
- "Consider checking whether 1 + 1e-8 == 1 in float32. 1e-8 is smaller than machine epsilon (≈ 1.19e-7). So float32 treats 1 + 1e-8 → 1. The difference disappears. Not 'becomes very small'—it becomes literally unrepresentable."

<figure class="dg">
<svg viewBox="0 0 420 216" role="img" aria-label="Number line between 1 and the next float32, 1 plus epsilon, where epsilon is 2 to the minus 23, about 1.19e-7. No float32 lies between them. 1 plus 1e-8 sits about one twelfth of the way, below the halfway mark, so it rounds back to 1."><title>Number line between 1 and the next float32, 1 plus epsilon, where epsilon is 2 to the minus 23, about 1.19e-7. No float32 lies between them. 1 plus 1e-8 sits about one twelfth of the way, below the halfway mark, so it rounds back to 1.</title><desc>Between 1 and 1 + ε float32 has no values, so 1 + 1e−8 rounds to the nearest one: 1.</desc>
<defs><marker id="d125ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">float32 near 1.0</text>
<path class="ln" d="M40,110 H380"/>
<path class="gr dash" d="M210,84 V130"/>
<circle class="fa" cx="60" cy="110" r="6"/>
<circle class="fa" cx="360" cy="110" r="6"/>
<circle class="fw" cx="85.1658" cy="110" r="4"/>
<text class="s mono wa" x="78" y="62">1 + 1e−8</text>
<path class="lw" d="M85.2,104 C80,84 66,86 62,101" marker-end="url(#d125ca)"/>
<text class="s wa" x="104" y="88">rounds to 1</text>
<text class="s mono" x="60" y="136" text-anchor="middle">1</text>
<text class="s m" x="210" y="148" text-anchor="middle">halfway</text>
<text class="s mono" x="360" y="136" text-anchor="middle">1 + ε</text>
<text class="s ac" x="210" y="176" text-anchor="middle">ε = 2⁻²³ ≈ 1.19e−7</text>
<text class="s" x="210" y="202" text-anchor="middle">no float32 value lies between the dots</text>
</svg>
<figcaption>Between 1 and 1 + ε float32 has no values, so 1 + 1e−8 rounds to the nearest one: 1.</figcaption>
</figure>

### Source 3: 0.1 + 0.2 ≠ 0.3 — the canonical lie in practice
**URL:** https://medium.com/@olivier.s/demystifying-floating-point-arithmetic-why-0-1-0-2-0-3-673b9c4bcf9a
**Author:** Olivier Soulet
- "Since binary is a base-2 numbering system, some decimal fractions cannot be represented precisely in binary, just as 1/3 cannot be represented precisely as a decimal fraction."
- "The repeating binary fraction for 0.2 implies that the binary representation is an approximation and not an exact representation."
- "var result = 0.1 + 0.2; console.log(result); → 0.30000000000000004 ... The result is not precisely equal to 0.3, but instead, it is a binary approximation. ... console.log(a + b === c); → false."
- "The fundamental point remains that the IEEE-754 binary floating-point used by float and double is really fast to calculate and useful for lots of things, but inherently imprecise for some values, and so you get that kind of issue. With float, you get true for 0.1 + 0.2 == 0.3, but you get false for 0.1 + 0.6 == 0.7."

## The single fact

Computers lie because 0.1 is the repeating binary 0.000110011..., and float32 keeps ≈ 7 digits while float64 keeps ≈ 16; 0.1 + 0.2 = 0.30000000000000004 is not a bug.

## Source list

1. `cs357-ieee754.md` — IEEE-754 layout, 0.1 repeating binary, epsilon as gap, relative-error bound, rounding modes
2. `receiptroller-eps.md` — epsilon as limit of meaningful info, float32/float64 precision, ULP, round-to-nearest-even
3. `0102-03.md` — the canonical lie: 0.1 + 0.2 ≠ 0.3 in JS, float vs double behaviour
