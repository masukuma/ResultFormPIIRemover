# M2, field detector: S_1' (S_1 repaired)

Round 1's M2 repaired in its weights by the local language model (NEURAL.md
§5), **stage A**, never promoted: a repaired version waits for a training
round to confirm it (the owner's decision), and round 2 trained from it
(`cards/m2-s2.md`). Registered in `nn/registry.json` as S_1'. M1 and R1 are
S_1's, unchanged.

## What it is

S_1 (`cards/m2-s1.md`) with **one weight changed**: in the heatmap's last
layer (`hm_out`, 32 head features to 10 classes), the weight from feature 5
to the class `comment_text`, from 0.0597 to 0.25. Thresholds as S_1.

- ONNX: `m2.onnx`, opset 17, 4,611,657 bytes, SHA-256
  `bcfe9ae9858b4dcb5eb92e344aace2c9122e6aa6d5db5173029faf749caa8f69`;
  against PyTorch, largest difference 9.9e-5, the same answers. Kept with
  its run on the project's cloud instance
  (`/home/user/nn-data/work/m4/s1r`), not in the repository.

## How it was made

- The fault (`m2wsp prepare --fault comments_signature`, from S_1's report
  under the comments policy): S_1's 97 flagged kind-1 signature boxes (72
  in the comments box that only the model calls a signature, 25 elsewhere),
  with the head's features computed once on their pages and on 150
  regression pages (2,853 fields S_1 and T0 agree on, 3,230 field boxes).
- The session (`m2wsp session`): the local language model on this machine
  (milestone 2's setup), shown the 340 programmable numbers as text, the
  fault in words and statistics of the features and class scores at the
  fault's boxes against agreed signatures, never a page. 22 tries in 63
  minutes, until its context was full (19,327 tokens generated, 5.6 a
  second); each reply's edit (JSON, at most 3 numbers) tried on the
  prepared pages. Two tries passed (no agreed field lost, no new field box,
  some fault boxes fixed); the first and smaller one was applied
  (`m2wsp apply`): 20 of the 97 fault boxes fixed, by the comments rule
  reading them as the comments' writing.

## Scores

The same as S_1 on every field and on page class and turn (the change
reaches only `comment_text`): gold set signature, ID, phone 0.953, 0.975,
0.977 at IoU 0.3; reference set 0.764, 0.879, 0.865; 5 names touched.

On the corpus, under the comments policy: 110 flagged kind-1 boxes, against
S_1's 100. The model now reads 50 more boxes in the comments box as
writing: 20 the rules don't take for signatures either (settled, left
readable) and 30 they do (a signature only the rules call one: flagged).
Signatures both readings take for one fall from 157 to 127, so stage B
would add fewer whole signatures: 139 pages over §0's margin (S_1: 168). The flagged share
of fields rises (0.131% against 0.119%), so it fails the rule that a round
may not flag more than the one before.

## Known failures

- The session's regression set counted the fields both models agree on,
  not the comments' signatures the policy masks (settled for the student),
  so the 30 it turned into flags went unseen until the round's report.
- Everything S_1's card lists.

## Use

None. Whether the repair is kept is decided by round 2 (NEURAL.md §12,
milestone 4).
