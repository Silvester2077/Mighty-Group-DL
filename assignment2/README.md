# Assignment 2 — Operation Night Shift

## Integrated handover

Start with [Part 3 setup and live commands](PART3.md). The two prerequisite workflows are [URL training and replay](CNN.md) and [HDFS training and replay](PART2.md). The private handoff is required for both CLI runs. Keep the private notebook, screenshots and CSVs outside public Git.

[Executed handover notebook with private previews omitted](03_handover/part3_handover.ipynb) · [Forecast table](artifacts/forecast.csv) · [Report and CISO brief](04_report/part3_handover_en.md) · [Defence guide](05_defence/part3_alikhan.md)

**Deep Learning in Cybersecurity · Weeks 3–4 · 25 marks**

## 1. Phishing detection results

**Sections 1.3 and 1.4** · [CNN notebook](01_phishing/part1_cnn.ipynb) · [Report](04_report/part1_cnn_en.md) · [Test metrics](artifacts/url_metrics.csv) · [Run instructions](CNN.md) · [Defence notes](05_defence/role2_en.md)

On 34,963 URLs from held-out domains, the character CNN missed 48 phishing URLs and raised six false alarms. TF-IDF missed 52 and raised nine. TF-IDF had a slightly higher average precision. The public notebook omits the two outputs containing example strings. The private package contains the fitted models and full outputs.

## 2. Assignment overview

The security operations team needs to review two kinds of alerts during a night shift. The first detector estimates phishing risk from URL text without visiting the site. The second examines a sequence of storage events for signs of a fault. Each detector returns a risk score and an alert decision for each input row.

Compare each neural network with a simpler model. Estimate the number of missed threats and false alarms, then integrate the two neural networks into `predict.py`. The live demonstration uses new inputs.

**Moodle deadline – 28 December 2026 at 23:59.** Each team of one to three students submits one ZIP. The report and individual defence are in English. The defence takes place in the practical session in week four.

All paths are relative to `assignment2/`. The following guide covers the full team assignment. The links in Section 1 point to the work on this branch.

Table 1. Assignment stages and marks.

| Stage | Task | Evidence | Marks |
| --- | --- | --- | ---: |
| [00. Setup](00_setup/README.md) | Obtain both datasets and agree on metrics, paths and checks | Reproducible splits with disjoint groups | Included below |
| [01. Phishing](01_phishing/README.md) | Compare TF-IDF with a character CNN and analyse errors | First notebook, two models and control examples | 6 |
| [02. HDFS logs](02_logs/README.md) | Compare event counts with a GRU or LSTM | Second notebook, two models and an event order experiment | 3 |
| [03. Handover](03_handover/README.md) | Integrate both detectors and forecast alert volume | Third notebook, `predict.py`, two output CSVs and a forecast | 1 |
| [04. Report and archive](04_report/README.md) | Assemble results, screenshots and run instructions | English PDF of 3–5 pages plus appendices and one ZIP | 5 |
| [05. Defence](05_defence/README.md) | Run the project, explain the evidence and change the code | About eight minutes per student | 10 |
| **Total** | **10 for implementation, 5 for the report, 10 for the defence** | | **25** |

## 3. Model comparison and integration

```mermaid
flowchart TD
    A["PhiUSIIL URLs"] --> B["01 · URL characters"]
    C["HDFS v1 logs"] --> D["02 · Block events"]
    B --> E["TF-IDF and logistic regression"]
    B --> F["CNN"]
    D --> G["Event counts and logistic regression"]
    D --> H["GRU or LSTM"]
    E --> I["Held-out comparison"]
    F --> I
    G --> I
    H --> I
    F --> J["03 · predict.py"]
    H --> J
    I --> K["04 · Report and forecast"]
    J --> K
    J --> L["05 · Live demonstration"]
    K --> L
```

Figure 1. The two baselines support evaluation. The script runs the URL CNN and the recurrent log detector. Include all four fitted models in the private submission.

## 4. Suggested schedule

Table 2. Suggested milestones for the team.

| Date | Work | Completion check |
| --- | --- | --- |
| 25 December | Data preparation and baselines | Verify labels, measure group overlap and agree on evaluation rules |
| 26 December | Parts 1 and 2 in parallel | Select weights and thresholds on validation data and document model inputs and outputs |
| 27 December | Final evaluation, error analysis and Part 3 | Save results and check that the script reproduces notebook decisions |
| 28 December | Package and rehearse before submission | Run the extracted package and have each student demonstrate both tasks |

Agree on checkpoint and CSV formats before training. Exchange results afterwards and try running another team member’s work from the written instructions.

## 5. Submission checklist

- [ ] Check the data and splits. Keep all sample URLs offline.
- [ ] Save two trained models, thresholds and plots for each task.
- [ ] Select architectures, parameters and thresholds before testing.
- [ ] Analyse errors, check ten separate fictional URLs and run the event order experiment.
- [ ] Run `predict.py` offline without training and save both outputs.
- [ ] Answer all nine questions, include both forecasts and make a recommendation to management.
- [ ] Verify screenshots, author contributions, commit hashes and disclosure requirements.
- [ ] [Check the archive](04_report/README.md#release) and [rehearse](05_defence/README.md#rehearsal) on every team member’s laptop.

## 6. Repository access

To open the CNN branch in a fresh checkout, run the following commands.

```bash
git clone --branch a2/handover https://github.com/Silvester2077/Mighty-Group-DL.git
cd Mighty-Group-DL/assignment2
```

After the handover branch is published, existing checkouts can use `git fetch origin`, `git switch a2/handover` and `cd assignment2`. Save local changes first. The repository root contains Assignment 1.

The written course guidance requires instructor approval for generative AI. The original project plan and checklists were prepared with AI assistance. The written instructions request disclosure in Appendix B when these materials are used. The existence of the plan does not establish permission.
