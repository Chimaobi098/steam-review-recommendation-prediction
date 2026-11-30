# Error analysis and language-filter inspection

These observations follow the frozen final evaluation; they did not trigger new tuning. Examples below were inspected in the saved output. They illustrate plausible difficulties, not proven causal explanations of individual weights. Labels are the authors' recommendation flags, not fresh sentiment annotations. Source references are file-line:review-index, not user identities.

## Errors from the strongest traditional model (unigram and bigram Naive Bayes)

| Source record | Actual → predicted            | Observation                                                                                                                                                                                                                                                         |
| ------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 265:1         | Recommended → not recommended | The reviewer disputes others' complaints: “its really not that bad” and “it has not crashed for me.” A bag of short phrases cannot reliably connect all mentions of crashes/glitches to the writer's rebuttal. Keeping negation helps but does not solve its scope. |
| 298:0         | Recommended → not recommended | “couldn't stop me from buying this game for a 4th time” expresses enthusiasm through a negative construction. Two-word features do not encode the whole expression.                                                                                                 |
| 225:1         | Not recommended → recommended | The review opens positively, then describes boredom, repetition and losing progress. Its final “i dont recomend it” also has missing punctuation and misspelling. Conflicting cues and spelling variants can obscure the final judgment.                            |
| 628:0         | Not recommended → recommended | Praise for art and concepts is followed by complaints about unfair challenge and luck. The final hope that developers improve it does not reverse the author's negative recommendation.                                                                             |
| 113:0         | Recommended → not recommended | The review mentions grinding, hackers, “rekt,” bugs and balancing problems, yet explicitly recommends the game. Domain terms are not inherently negative, and complaints may be concessions within a positive review.                                               |
| 1945:0        | Not recommended → recommended | A hardware-heavy review complains it cannot exceed 30 fps and needs optimization. The system needs the performance complaint, not simply the presence of a familiar gaming term.                                                                                    |

The contrast matcher also retrieves 383:0, an insulting analogy containing “but”; this is not a straightforward mixed-opinion example. The slang matcher retrieves 1441:5 because “co op” contains “op,” illustrating that automatic category labels can be false matches. Do not treat the regex slice counts as counts of verified linguistic phenomena. Sarcasm is not automatically labeled; humor/analogy examples would require additional human annotation before making quantitative claims.

## What changed with DistilBERT on the UNB VM

All models used the same 4,535 test reviews. The archived predictions show how adding bigrams changed the two kinds of Naive Bayes errors.

| Test outcome                                            | Unigram Naive Bayes | Unigram and bigram Naive Bayes |
| ------------------------------------------------------- | ------------------: | -----------------------------: |
| Not recommended predicted as recommended (548 actual)   |                 293 |                            213 |
| Recommended predicted as not recommended (3,987 actual) |                 171 |                            258 |
| Total errors                                            |                 464 |                            471 |
| Macro-F1                                                |              0.7332 |                         0.7639 |

Adding bigrams caught 80 more of the minority-class reviews and incorrectly rejected 87 more recommended reviews. That trade-off explains how macro-F1 rose even as the total error count increased by seven.

The later DistilBERT run selected epoch 2 by validation macro-F1 (0.8110). On the same test set it reached **0.8130 macro-F1 and 92.64% accuracy**. The reported accuracy corresponds to 4,201 correct predictions and **334 errors**, or **137 fewer errors** than bigram Naive Bayes. This is a net difference across all reviews. To determine which of the examples above DistilBERT corrected, match each source record to its prediction in the VM run’s `test_predictions.json`. The archived predictions in `results/` cover the five traditional models only.

## Language filtering: fixed 40-review inspection

The saved sample contains 20 reviews predicted English and 20 rejected reviews, sampled with seed 2026. The retained examples inspected are plausibly English, including typos and gaming language. This small inspection is not a language-identification accuracy estimate.

There are clear false exclusions in the rejected sample:

- 5702:3: “amazing i love it” was predicted Italian.
- 20388:2: “best survival game” was predicted French.
- 5835:2: “mlg, 11/9 ign ninja pack = rekt.” was predicted Croatian; it is gaming slang and an English-like meme fragment.

Other rejected examples include substantial Portuguese, Spanish, Thai and Chinese text, confirming that the original file was not English-only. Very short examples such as “fedoras!!!” are ambiguous and should not be confidently classified by manual glance either.

The rule remained unchanged after inspection: retain top language `en`, using all available languages. Consequently the final corpus is **automatically selected English**, not a perfectly verified English dataset. Results may be biased away from short/slang-heavy text. This is a concrete limitation to acknowledge in the report. Changing the language policy now would create a new experiment; it must not be justified by a desire to improve the already-seen test score.

## What the result supports

Bigrams improved observed NB macro-F1 on this split, especially recovery of the minority not-recommended class. They did not eliminate negation, mixed-opinion, spelling or domain-language errors. No statistical-significance or generalization-to-all-Steam-users claim is made. Inspection of a few errors does not establish which phenomenon dominates the entire error population.
