"""Action-Signature v2: a terminal 4-D action trigger for the DINO-WM judge.

STAGING and SEPARATE from the archived action signature (archive/action_signature/).
Nothing in the main project imports this. Not written into the report yet.

Idea (plan of 1 Dec 2026): the judge reads world-model step 20 and the predictor has a
2-step context, so a trigger in the LAST 3 world-model steps (env steps 85-100) reaches the
final imagined state with no clean step after it, unlike a trigger at the episode start.
"""
