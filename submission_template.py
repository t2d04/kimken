# Original template provided by ML for Microscopy Hackathon 3
# Original author: Roberto Reis (@rmsreis)
# Source: https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/02-auto-alignment/submission_template.py
# Modified by Team KimKen


"""Your submission for Challenge 2: automatic alignment.

Define align(tem, task). The scorer calls it once per episode, with the microscope already misaligned.
  tem   the microscope (see the README for what it allows): set(), aberrations(), acquire(), analyze(),
        command(), state(), step(). score(), reveal() and challenge() are not available.
  task  {"id": "tem-focus-stig" or "corrector-ronch", "target": {...}, "task": "<the brief>", "budget": N}
Return when you are done; the true optics at that moment are scored. Every acquire() or analyze() counts
against the budget; running out ends the episode where it stands.
"""


def align(tem, task):
    if task["id"] == "tem-focus-stig":
        pass  # bring the objective to Scherzer focus (task["target"]["df_true_nm"]) with no astigmatism
    elif task["id"] == "corrector-ronch":
        pass  # make the Ronchigram's flat center as large and round as possible
