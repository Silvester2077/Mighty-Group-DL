[← Handover](../03_handover/README.md) · [Assignment 2](../README.md) · [Defence →](../05_defence/README.md)

# 4. Report, evidence and Moodle submission

[Phishing report for Sections 1.3 and 1.4](part1_cnn_en.md) · [CNN screenshots](screenshots/)

**5 marks.** Structure and presentation carry 1 mark, screenshots 1, analysis 2, and reproducibility and contribution disclosure 1. Write the report in English and use the team’s measured results.

## 4.1 PDF structure

Name the file `DLC_A2_<TeamName>_report.pdf`. Use the same team name in the PDF and ZIP filenames. The main text takes **3–5 pages**, with appendices outside that limit. Number the tables and figures and refer to specific items in Appendix A. The following five-page plan follows the section order in the brief.

Table 1. Suggested report structure.

| Page | Sections | Coverage |
| --- | --- | --- |
| 1 | Abstract, Introduction | Two detection tasks, baselines and key findings |
| 2 | Part 1. The phishing wave | Domain separation, normalisation, model comparison, errors and controls |
| 3 | Part 2. The silent cluster | Block selection, unseen sequences, event order and three decisions |
| 4 | Part 3. The handover | Script usage, forecasts for both streams and a 100–150 word CISO brief |
| 5 | Discussion, limitations and conclusion, References | Generalisation limits, model recommendations, data and method sources |

Support each conclusion with a numerical observation, a plausible explanation and a limitation. For example, interpret the change in PR-AUC after shuffling alongside the fraction of sequences that actually changed order. Address [all nine questions](../05_defence/README.md#questions) in the corresponding sections.

## 4.2 Appendix A. Notebook evidence

Every screenshot should show **cell code, output and execution count** at a readable size. Label it with the assignment step and refer to it from the main text. Split an overly long cell into logical units, execute them and capture the results again. A01–A17 identify evidence groups. A group can contain more than one image.

Table 2. Evidence checklist.

| Check | ID | Step | Required evidence |
| --- | --- | --- | --- |
| ☐ | A01 | 1.1 | Row and domain counts, classes, length histogram, HTTPS and www comparison |
| ☐ | A02 | 1.2 | Split sizes and three zero domain intersections |
| ☐ | A03 | 1.2 | Selection of C and PR-AUC before and after normalisation |
| ☐ | [A04](screenshots/A04.png) | 1.3 | CNN class, vocabulary size, L and parameter count |
| ☐ | [A05](screenshots/A05.png) | 1.3 | Training loop, best checkpoint and early stopping |
| ☐ | [A06](screenshots/A06.png) | 1.3 | CNN learning curves with labelled axes |
| ☐ | [A07](screenshots/A07.png) | 1.3 | URL model test results and CNN confusion matrix |
| ☐ | A08 | 1.3 | Five test misses and five false alarms in the private package |
| ☐ | A09 | 1.4 | Ten separate controls with property, score, threshold and outcome in the private package |
| ☐ | A10 | 2.1 | Sample size, labels, lengths, event vocabulary size, block overlap and sequence groups |
| ☐ | A11 | 2.3 | Recurrent model class with packing, dimensions and parameter count |
| ☐ | A12 | 2.3 | GRU or LSTM learning curves |
| ☐ | A13 | 2.3 | Both models on all blocks and unseen sequences |
| ☐ | A14 | 2.3 | Shuffle verification, original and shuffled PR-AUC and change |
| ☐ | A15 | 2.4 | Two detected anomalies and one miss, scores and interpreted events |
| ☐ | A16 | 3.1 | `predict.py` on the URL controls and the first output rows |
| ☐ | A17 | 3.1 | `predict.py` on 20 blocks and the first output rows |

Match the outputs to the exact weights and thresholds included in the archive. Exclude personal paths, tokens and unrelated tabs. Use genuine outputs and execution counts.

## 4.3 Appendix B. Contributions

- Record actual team members, their contributions, changed files and corresponding commit hashes. Check `git log --oneline -- assignment2/` at the repository root and `git show --stat <commit>` for individual changes.
- Describe how each person checked the results. Distinguish planning from code authorship.
- The written brief requests a record of each permitted use of generative AI, including the tool, purpose, material retained and human verification. This includes help interpreting the requirements and preparing the plan if used. State permission only when confirmed.
- Confirm the current team membership independently of Assignment 1.

<a name="release"></a>

## 4.4 ZIP contents

**One team member** submits `DLC_A2_<TeamName>.zip` to Moodle by **28 December 2026 at 23:59**. Verify the time in Moodle. Assemble the files from an explicit list and put the entry point at the extracted root.

Table 3. Suggested archive paths and checks.

| Path | Check |
| --- | --- |
| `DLC_A2_<TeamName>_report.pdf` | The main text and both appendices open and are readable |
| `01_phishing/part1_phishing.ipynb` | Executed with saved outputs and no errors |
| `02_logs/part2_logs.ipynb` | Executed with saved outputs and no errors |
| `03_handover/part3_handover.ipynb` | Shows both runs and the comparison with notebook results |
| `predict.py` and required `src/` modules | Run independently of the original checkout and Jupyter |
| `README.md` | English installation instructions, data locations, notebook order and both inference modes |
| `requirements.txt` | Tested versions pinned with `==` |
| `models/` | Both `.pt` checkpoints, both baselines, vocabularies, preprocessing settings and thresholds. Combined size below 50 MB |
| `artifacts/` | Compact split manifests, final tables and essential reproducibility files |
| `redteam_urls.csv` and `redteam_scored.csv` | Ten control rows and their results |
| `hdfs_20.csv` and `hdfs_20_scored.csv` | Required saved output and the proposed 20-row input for replay |

Exclude both source datasets, full split exports, the instructor’s case pack, other students’ work, `.git/`, `.venv/`, caches, keys and temporary files. Check that the ZIP contains no absolute paths before extracting it.

Git ignores `models/` and `*.pt`. Moodle requires the trained files, so copy them from the verified local run. Explain how notebooks locate the Assignment 2 root. The presence of a `src/` directory alone is ambiguous. A GitHub source ZIP omits the models and includes Assignment 1 material.

## 4.5 Final verification

- [ ] Extract into an empty directory outside the checkout. Check that imports and paths work independently of the author’s computer.
- [ ] Install `requirements.txt` in a clean environment and run `python -m pip check`.
- [ ] Aim for less than 50,000,000 bytes across all uncompressed model files. Verify that both baselines and networks reload after compression or resaving.
- [ ] Run [both commands](../03_handover/README.md) offline with fresh output names. Compare scores and decisions with the references.
- [ ] Verify that the data instructions support training reproduction. Run notebooks in order 1, 2, 3 without relying on Assignment 1.
- [ ] Review the PDF, nine answers, all screenshot groups, Appendix B and the ZIP contents.
- [ ] Give each student a working copy and local HDFS test access for the three random demonstration blocks. Submit one ZIP per team.
