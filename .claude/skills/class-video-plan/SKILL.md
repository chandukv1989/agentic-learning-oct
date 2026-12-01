---
name: class-video-plan
description: Build a video plan for a class folder. Reads the code files and outputs a table of a basics video, then a short theory video before each code walkthrough. Use when the user asks for a video plan, topics or theory outline for a class (e.g. class-2).
---

# Class video plan

Input: a class folder, given as an argument (e.g. `ai-foundations-lab/class-2`). If none is given, ask which class.

## Steps

1. List the folder and read every `.py` file. Treat `.json` files as sample output and skip them unless they hold config the code depends on.
2. For each code file, note the concepts it teaches and the problem each one solves for AI agents.
3. Decide whether a **basics video** is needed: only for concepts the files use that a beginner may not know. Skip it, and say so, if the class has no new prerequisites.
4. Build one pair per code file: a short **theory video** (before) and the **code walkthrough**. Merge two theory videos only when their concepts are closely related, and say so.
5. If the user has said a walkthrough is already recorded, mark it `Done`.

## Output

One table, in this shape:

| # | Video | Type | Length |
|---|---|---|---|
| 0 | Basics for <class topic> | Theory | 8–10 min |
| 1 | Theory: <concept> | Theory | 2–3 min |
| 2 | <file> walkthrough | Code | 3–5 min |

Then, under the table:

- **Basics video:** the specific things to cover, and what to skip.
- **Each theory video:** one concept, a few slides, no code, and a one-line preview of the walkthrough.
- **Merge option:** which theory videos could be combined to record fewer videos.

## Rules

- Output inline only. Do not create files or artifacts.
- Do not write narration or scripts unless the user asks. Offer once at the end.
- Keep the theory videos concept-level. The code details belong in the walkthroughs.
- Add a short "fix before recording" list only if you spot real problems in the code (hard-coded keys, code that runs on import, and so on).
