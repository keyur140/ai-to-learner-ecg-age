# FAQ

**Are there human participants?**
No. The learners are open-source language models and small neural networks. A study with people is planned later, using the same cues and tests.

**Why preregister a computational study?**
With thousands of learners almost any difference becomes "significant". The 3-point bar, the tests and the stopping rule were fixed in advance, so the result can't be shaped after the fact.

**You ran a pilot on real data first. Isn't that a problem?**
It's disclosed in full. The pilot used folds 1-9 only. Fold 10 and the held-out device, which the confirmatory test uses, were sealed and never opened. Every change made after the pilot is listed with its date and reason in `prereg/PILOT_DISCLOSURE.md`, which is part of the registration.

**What did the pilot show?**
Feedback practice helped a lot. The AI's cues did not beat feedback-only practice, but real cues beat scrambled cues in the main run. It's exploratory, with one model and 30 learners per group. See [[Pilot results]].

**What if H1 fails?**
That will be reported plainly. A TOST equivalence test then says whether it is a real null (the cues add less than 3 points) or inconclusive.

**Can language models already know ECG facts?**
Yes, and that's tested in two ways: a prior-knowledge probe, asked both ways round, and a blinded run where the measurement names are hidden.

**Can I re-run it?**
Yes. `python run_study.py smoke` runs in a few minutes on CPU, and the full validation takes about an hour. The confirmatory run needs a GPU. See [[Reproduce the study]].

**Was AI used to write this?**
The research questions, hypotheses and design choices are the author's, and each is recorded in `DECISIONS.md`. Code and drafts were written with help from an AI assistant (Claude, by Anthropic) under the author's direction, and checked by the author.
