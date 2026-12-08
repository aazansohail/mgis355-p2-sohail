# AI disclosure

**AI tool used:** Claude (Anthropic), as a coding assistant that could run code.

## What I did
- **Framed the problem.** I chose startup-exit prediction because VC screening is a real one-case-at-a-time decision: meet or pass, before the outcome is known. In my checkpoint (Nov 15) I set the decision, the grain ("one row per company, as of its first funding round") and the target (acquired or IPO within 5 years).
- **Made the five graded decisions before any model existed.** At the checkpoint I set the feature list with a time test for each feature and flagged total funding, round count and status as leakage. I chose a time split over a random split, because a screener scores startups funded after the training data. I defined the baseline a screener would actually use (Series A or a dollar cutoff), and I set the 10:1 cost ratio that drives the threshold. The final project keeps all five.
- **Found the first data problem.** During my checkpoint data load I found first-round dates set to placeholders (1960-01-01, about 120 before 2000).
- **Verified the output myself.**
  - I tested the deployed app. The default Series A case scores 21.8% (Meet), and ticking "investor count not recorded" drops it to 10.4% (Pass), which matches the weak segment in the model card.
  - I followed the "Traced number 2" cell in `model.ipynb` and confirmed that the hand calculation (logit −1.2753, probability 0.2184) matches the app's 21.8%.
  - I worked through the leakage check until I could explain why the investor count is a real signal and not leakage.
- **Shipped it.** I created the GitHub repository and the Streamlit deployment under my own accounts, and I recorded and narrated the video myself.

## What the agent did
I used it to turn my checkpoint decisions into working code and first drafts.
- **Data access.** Kaggle downloads were blocked in its sandbox, so it pulled the same Kaggle files from a public GitHub mirror. It checked the mirror two ways: an MD5 match against a second, independent mirror, and every row count matching my checkpoint.
- **Code.** It wrote `make_extracts.py`, `model.ipynb` and `app.py` to implement my checkpoint decisions (grain, target, features, split, baseline and costs). It ran the notebook twice in separate environments (identical outputs) and tested the app headlessly.
- **Data checks and first drafts.** It flagged data problems 2 to 6 in `data.md`, and wrote first drafts of the model card, data note and verification log from the notebook's outputs.

## Where I overrode the agent
The agent's app put every category seen in training into the dropdowns, including industries and round types with fewer than 30 training rows. The model lumps all of those into one shared "rare" group, so they score identically: nanotech, legal and any other rare industry all give 18.5% for the same startup, and "grant" and "other" both give 21.5%. A user comparing them would read a difference that isn't there. I limited the dropdowns to the categories the model learned separately, plus one clearly labelled "rare, scored as one group" option for each.

## One place the agent was wrong
Its first version of the app showed an "expected cost of meeting vs passing", calculated straight from the predicted probability. When the cost slider moved, the app could say "Pass" while the expected-cost line said meeting was cheaper. The cause: the model over-predicts on the 2008 cohort (13.6% predicted vs 11.5% actual), so its raw probabilities can't be multiplied by costs as if they were exact. The 0.13 threshold already corrects for that, because it was tuned on validation data. The expected-cost display was removed.
