# Error analysis: `xlmr-headtail256` on the test set

23 of 200 reviews were misclassified: 11 English (5 false positives, 6 false negatives) and
12 Malay (7 false positives, 5 false negatives). The full list is in `errors.csv`.
The patterns below come from reading the errors. They are interpretations, not measured causes.

## Patterns

| Pattern | Example ID | What happens |
|---|---|---|
| Mixed review: praise and complaints together | `en/test/4574`, `en/test/20138` | Says the film is likeable but disappointing (negative), or predictable but enjoyable (positive). |
| Grim or sleazy vocabulary in a positive review | `en/test/16101`, `en/test/13324` | Words about the subject matter appear to outweigh the verdict. |
| Implied or indirect sentiment | `ms/positive/279`, `ms/negative/271` | "Saya berjuang untuk mencari sesuatu yang tidak baik" (hard to find anything bad) is praise built from negative words. "Anda boleh mencari filem yang lebih baik di YouTube" is criticism built from positive words. |
| Malay fragment with little or no clear sentiment | `ms/positive/167`, `ms/positive/145` | A short sentence cut from a longer review may not carry the review's label on its own. |
| Unnatural translation | `ms/negative/202`, `ms/negative/288` | Literal phrases such as "zillion kali dari realiti" are hard to interpret. |

## Limits

- One seed, and only 50 test reviews per language and sentiment group. One review is 2 points within a group.
- Malay items are translated sentences, while English items are full reviews, so the two scores are not like for like.
- Possible translation overlap between the English and Malay sources is unresolved (see `docs/dataset_preparation.md`).
- Errors were not compared review by review with the baseline, because the package has no baseline predictions.
