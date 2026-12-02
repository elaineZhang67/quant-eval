# Criterion validity analysis

## Definition

For a context \(x\), both the human target and an automatic measure give a
strict descending order of the eligible categories. For every unordered pair
of distinct eligible decisions \(\{i,j\}\), I check whether the two rankings
put \(i\) and \(j\) in the same order. The criterion validity is

\[
V = \frac{\text{number of concordant decision pairs}}
         {\text{number of all eligible decision pairs}}.
\]

Thus, \(V=1\) means complete agreement and \(V=0.5\) is chance-level pairwise
agreement. With strict rankings and no ties, Kendall's
\(\tau = 2V-1\). The TSV files are joined by phrase, because their row orders
are different.

## Results

| Use scenario | Contexts | Eligible pairs per context | Measure | Concordant / total | Criterion validity | Kendall's tau |
|---|---:|---:|---|---:|---:|---:|
| All phrases, all 20 categories | 1,000 | 190 | Delta a | 128,751 / 190,000 | 0.677637 | 0.355274 |
| All phrases, all 20 categories | 1,000 | 190 | Delta b | 143,561 / 190,000 | **0.755584** | **0.511168** |
| Phrases starting with `the`, all 20 categories | 100 | 190 | Delta a | 18,846 / 19,000 | **0.991895** | **0.983789** |
| Phrases starting with `the`, all 20 categories | 100 | 190 | Delta b | 14,287 / 19,000 | 0.751947 | 0.503895 |
| All phrases, target's top 3 categories only | 1,000 | 3 | Delta a | 3,000 / 3,000 | **1.000000** | **1.000000** |
| All phrases, target's top 3 categories only | 1,000 | 3 | Delta b | 1,994 / 3,000 | 0.664667 | 0.329333 |

## Answers

1. Without extra deployment restrictions, Delta b has greater criterion
   validity: 0.755584 versus 0.677637 for Delta a.

2. Among the 100 contexts whose first word is `the`, Delta a is much better:
   0.991895 versus 0.751947. For example, for `the rest of the day`, Delta a
   exactly reproduces the complete target ranking, while Delta b has pairwise
   validity 0.731579 for that phrase.

3. If system decisions are guaranteed to lie in the target's top three,
   Delta a is perfect on the comparisons that can matter: 1.000000 versus
   0.664667 for Delta b. For `in such a way as`, the target top three are
   `[10, 12, 15]`. Delta a keeps that order, while Delta b orders those three
   as `[10, 15, 12]`, reversing categories 12 and 15.

4. Adopt Delta b for a general-purpose deployment in which phrases need not
   begin with `the` and systems may choose any of the 20 categories. Its
   overall validity is about 7.79 percentage points higher. A concrete example
   is `it was one of those`: Delta b exactly matches the full target order,
   whereas Delta a has validity 0.578947 for that context.

   Adopt Delta a when the real input distribution is restricted to phrases
   beginning with `the`, or when the only practically possible decisions are
   the target's top three categories. It is specifically aligned with those
   regions even though it is weaker over the unrestricted domain. If both
   restrictions apply, Delta a remains the clear choice. If the deployment
   distribution later changes, recompute validity with weights that match the
   new context and decision distributions rather than relying on the global
   result alone.

## Reproduction

Run from this folder:

```bash
python3 criterion_validity.py
```

The script uses only the Python standard library. It validates all rows,
matches files by phrase, prints the results, and writes
`results/criterion_validity_results.tsv`.
