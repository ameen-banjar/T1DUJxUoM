# Validation Protocol for T1DUJxUoM Digital Twins on a New Type 1 Diabetes Cohort

Protocol version 1.0, released with T1DUJxUoM v5.1.0. The thresholds and endpoints below are fixed in
this version before any new cohort is accessed. A later change is made only in a new, dated version
of this file, and the reason for the change is stated in it.

This document has three parts. Part A gives a generic protocol that applies to any cohort of people
with type 1 diabetes (T1D), whatever the country. Part B instantiates Part A for a retrospective,
de-identified Saudi cohort. Part C lists the milestones, the measurable targets and the timeline
of a next phase in which the protocol would be carried out.

**Scope.** The protocol covers a technical validation of patient-specific digital twins on
retrospective records. It is not a clinical trial. No participant is contacted, no treatment is
changed, and no output of the twin is used for a clinical decision. Also, the technical team never
receives identifiable data.

---

## Part A. Generic protocol (any T1D cohort)

### A1. Design

The study is a retrospective, observational secondary use of routinely collected diabetes-device
data. One digital twin is built for each participant from that participant's own record, as in the
published method (Front. Endocrinol. 17:1958918). Thus, the unit of analysis is the participant, and
every result is reported per participant before it is summarized over the cohort.

### A2. Population and eligibility

**Inclusion criteria.**

- I1: a clinical diagnosis of T1D recorded by the treating team,
- I2: intensive insulin therapy (insulin pump, automated insulin delivery or multiple daily
  injections) with bolus doses recorded electronically,
- I3: continuous glucose monitoring (CGM) during the record, and
- I4: age 18 years or older at the start of the record (a pediatric extension needs a separate
  version of this protocol).

**Exclusion criteria.**

- X1: pregnancy during the record,
- X2: type 2 diabetes, monogenic diabetes or diabetes after pancreatectomy, and
- X3: a record in which carbohydrate intake is never logged.

**Data-sufficiency criteria (checked by `tools/check_eligibility.py`).** These criteria decide whether
a record has enough information to build and test a twin. The thresholds are proposed values.
Except for E2, they are not taken from a consensus document. Hence, results are reported both for
all included participants and for those who meet E1 to E6.

| ID | Criterion | Threshold | Reason |
|---|---|---|---|
| E1 | Monitoring span | at least 28 days | The 60/20/20 chronological split must leave a test part of several days |
| E2 | CGM wear | at least 70% of expected 5-minute readings | International consensus on CGM metrics (Battelino et al., 2019) |
| E3 | Native sampling interval | at most 5 minutes | The twin works on a 5-minute grid; 15-minute sensor histories are flagged |
| E4 | Bolus logging | at least one bolus on 70% or more of monitored days | The insulin response can be learned only from logged doses |
| E5 | Carbohydrate logging | at least two entries on 50% or more of monitored days | The carbohydrate response needs logged meals |
| E6 | Basal information | pump basal rate or logged long-acting dose present | Basal insulin is an input of the twin |

For instance, on the two published cohorts the checker finds that 7 of 13 Manchester participants
and 9 of 12 OhioT1DM participants meet E1, E2 and E4 to E6. Only 4 of the 13 Manchester participants
also meet E3. The main findings of the paper hold in these subgroups (v5.1.0 evaluation). The
figures are given only to show how the criteria behave on real data. They were obtained after the
thresholds were chosen and are not part of the validation of any new cohort.

### A3. Data elements and format

Each participant's record is exported as one CSV file with the columns below. Column names may
differ; the checker and the pipeline accept a mapping (`--map`).

| Element | Unit | Notes |
|---|---|---|
| Timestamp | local time | Converted to a regular 5-minute grid |
| CGM glucose | mg/dL | mmol/L is multiplied by 18.016 |
| CGM observed flag (optional) | 0/1 | 1 for a native sensor reading, 0 for a filled value |
| Bolus insulin | U | 0 when none |
| Basal insulin | U/h, or long-acting dose in U | Pump rate or injected dose |
| Carbohydrate intake | g | 0 when none |
| Device type | text | Pump, AID or injections; CGM model |

For transfer between systems, the elements map to HL7 FHIR resources: `Observation` for CGM
readings, `MedicationAdministration` for insulin doses, and `NutritionIntake` (FHIR R5) or
`Observation` for carbohydrate entries. Also, the CGM data elements follow the recommendations of
the Diabetes Technology Society on integrating CGM data into electronic health records (iCoDE). In
other words, a partner who already exports CGM data in that form needs no special extraction.

### A4. Preprocessing

The preprocessing is the one used in the paper. Readings are placed on a 5-minute grid. Gaps of up
to 30 minutes are filled by linear interpolation, and the filled readings are recorded; longer gaps
are left out. Insulin on
board (IOB) and carbohydrate on board (COB) are computed with first-order exponential decay
(time constants 180 minutes and 120 minutes). The time of day is encoded as sine and cosine, and
weekends are flagged.

### A5. Building the twins

Each participant's record is split chronologically into training (first 60%), validation (next 20%)
and test (last 20%) parts. The scaler is fitted on the training part only. The six configurations of
the paper (`FullCore`, `Vanilla`, `NoMask`, `NoMono`, `NoIOB`, `NoCOB`) are trained with five random
seeds (42 to 46). The checkpoint with the lowest validation error is kept. The test part is used
once, for the endpoints in A6.

### A6. Endpoints

All endpoints are computed on the held-out test part, per participant, and compared with naive
persistence. Then they are summarized over participants.

**Primary endpoints.**

1. **Insulin-response direction:** the proportion of participants whose twin lowers glucose after a
   simulated bolus (negative dose-response slope over 2 to 15 U).
2. **Forecast accuracy against persistence:** root-mean-square error (RMSE) at 30, 60 and
   120 minutes of autoregressive rollout.

**Secondary endpoints.**

- Accuracy: mean absolute error and Clarke error-grid zones at 5, 30, 60 and 120 minutes.
- Clinical safety: the rate of zone D and zone E predictions; sensitivity and precision for glucose
  below 70 mg/dL and above 180 mg/dL; predicted versus observed time in range (70 to 180 mg/dL),
  time below range and the Glycemia Risk Index.
- Physiological plausibility: the magnitude of the insulin effect per unit at 120 minutes, compared
  with the participant's expected effect from the 1800 rule (insulin sensitivity factor = 1800 /
  total daily dose); the time of peak effect; monotonicity across doses; the carbohydrate response.
- Uncertainty: empirical coverage and width of 90% intervals from the seed ensemble, from split
  conformal calibration and from normalized conformal calibration; the ability of the ensemble
  spread to flag predictions outside Clarke zone A (area under the ROC curve).
- Robustness: all endpoints in subgroups by therapy (pump or AID versus injections), CGM sampling
  interval and the eligibility subset E1 to E6.

### A7. Statistical analysis

Seeds are averaged within each participant first, so each participant counts once. Paired
comparisons with persistence or between configurations use the Wilcoxon signed-rank test. The
Holm method corrects for the number of comparisons within each endpoint family. Proportions are
reported with Wilson 95% confidence intervals. Medians and differences are reported with
participant-level bootstrap 95% confidence intervals (10,000 resamples). Moreover, every endpoint is
reported whatever its result; a failed target is reported as a failed target.

### A8. Sample size

The sample size is chosen for precision, because the protocol estimates proportions and paired
differences rather than testing a single hypothesis.

- With 50 eligible participants and an expected sign-correct proportion near 90%, the 95% confidence
  interval has a half-width of about 8 percentage points. With 100 participants it is about
  6 points.
- With 50 participants, a paired Wilcoxon test at a two-sided alpha of 0.05 has 80% power to detect a
  standardized paired difference of about 0.41.
- On the two published cohorts, 54% and 75% of participants met criteria E1, E2 and E4 to E6.
  Thus, about 70 to 95 records should be screened to reach 50 eligible participants.

The target is therefore **at least 50 eligible participants**, which is twice the 25 participants of
the published study. A smaller number is analyzed and reported, with its wider confidence intervals,
rather than left unreported.

### A9. Data governance (all sites)

- Identifiable data stay with the data holder. The technical team receives only de-identified files
  under a written data-sharing agreement.
- Processing runs on institution-owned computers. No patient data are placed in this repository, on
  public cloud services or in online backups.
- Only aggregate results (cohort summaries, figures, statistics) are published. Per-participant
  results are kept with the data.
- Fitted per-participant checkpoints are not released, because they are fitted to one person's
  record.

### A10. Reporting

Results are reported following the TRIPOD+AI statement (Collins et al., BMJ 2024). The code version,
the protocol version and the eligibility output are archived together in a tagged release, so that
every reported number can be traced to the code that produced it.

---

## Part B. Instantiation for a Saudi T1D cohort

### B1. Roles

The study needs a clinical partner because the technical team does not hold patient records and
does not treat patients. The roles are the following:

| Party | Role |
|---|---|
| Clinical partner (a Saudi hospital or diabetes center with CGM users) | Owns the records, obtains ethics approval, extracts and de-identifies the data, holds the re-identification key, reviews the clinical interpretation |
| University of Jeddah technical team | Runs the eligibility check, builds and evaluates the twins, reports aggregate results |
| Ethics committee of the partner institution | Reviews and approves the study, decides on the waiver of individual consent for retrospective de-identified data |

A clinical partner has not yet been engaged. Hence, engaging a partner is milestone M1 (Part C).

### B2. Ethics and data protection

- **Ethics.** The study is submitted to the research ethics committee of the partner institution,
  which is registered with the National Committee of Bioethics under the Saudi Law of Ethics of
  Research on Living Creatures. A waiver of individual consent is requested on the grounds that the
  study is retrospective, uses de-identified data and has no contact with participants. The
  committee's decision is final.
- **Personal Data Protection Law (PDPL).** Health data are sensitive personal data under the PDPL,
  which is supervised by the Saudi Data and Artificial Intelligence Authority (SDAIA). Thus, the data
  are de-identified at the partner site before transfer; they are processed only inside the Kingdom,
  on University of Jeddah computers; access is limited to named team members; and the data are
  deleted at the end of the agreed retention period. The data-sharing agreement records the
  purpose, the data elements, the retention period and the deletion.
- **Saudi Food and Drug Authority (SFDA).** In this protocol the twin is a research tool. It is not
  placed on the market, and its outputs are not used for diagnosis or treatment. If a later version
  were intended for clinical use, it would be assessed against SFDA requirements for software as a
  medical device and for AI-based medical devices before any clinical deployment. A pre-submission
  consultation with the SFDA is part of milestone M4.

### B3. Saudi patient factors

The Saudi cohort is expected to differ from the Manchester and Ohio cohorts in ways that matter to a
digital twin. Each factor below is handled as a pre-specified subgroup or a recorded covariate:

- **Ramadan fasting.** Meal timing, insulin doses and basal rates change during Ramadan. Ramadan days
  are identified from the Hijri calendar and analyzed as a separate subgroup.
- **Diet and meal timing.** Late evening meals and carbohydrate-rich meals change the carbohydrate
  response. The distribution of logged meal times and sizes is reported.
- **Therapy and devices.** Many Saudi patients use multiple daily injections and intermittently
  scanned CGM systems, some of which store 15-minute readings. Criteria E3 and E6 flag these
  records, and therapy and sensor type are subgroups.
- **Climate and activity.** Seasonal heat changes activity and insulin absorption. The calendar month
  is recorded, and results are reported by season if the record spans more than one.

### B4. Steps for data access

- Step 1: agree on the protocol and the data-sharing agreement with the clinical partner.
- Step 2: the partner submits the study to its ethics committee (B2).
- Step 3: after approval, the partner runs `tools/check_eligibility.py` on its own computers, so that
  only eligibility counts leave the site at this stage.
- Step 4: the partner de-identifies the eligible records (removes names, record numbers and exact
  dates of birth; shifts dates by a participant-specific offset while keeping Ramadan days marked)
  and transfers them to the University of Jeddah by an encrypted channel.
- Step 5: the technical team runs A4 to A7 and sends the aggregate results to the partner for
  clinical review.
- Step 6: the aggregate results are published; the de-identified data are deleted at the end of the
  retention period.

### B5. If no clinical partner is found

If no partner agreement exists within the first three months, the validation proceeds on additional public
T1D datasets (for example MetaboNet or DiaTrend) to test the twin on larger and more diverse cohorts.
The search for a Saudi partner continues in parallel. In that case the Saudi validation is reported
as not yet done; it is not replaced by the public data.

---

## Part C. Milestones, measurable targets and timeline

Part C is a plan for carrying out this protocol. It assumes a phase of 12 months, counted from the
start of that phase, and it depends on a clinical partner, ethics approval and funding for that phase.

| Milestone | Months | Deliverable | Measurable completion criterion |
|---|---|---|---|
| M1 Partner and approvals | 1-3 | Signed data-sharing agreement; ethics submission | Agreement signed and ethics application submitted by month 3 (otherwise B5 applies) |
| M2 Data and software validation | 3-6 | Eligibility report; preprocessing; documented software tests | At least 50 eligible participants (or the reached number reported); all repository tests pass; software documentation organized along IEC 62304 life-cycle activities |
| M3 Twin evaluation and improvement | 6-9 | Twins for all eligible participants; A6 endpoints; improved horizon and uncertainty | Targets T1 to T5 below, each reported as met or not met |
| M4 Report and translation plan | 9-12 | Aggregate report; tagged software release; SFDA pre-submission consultation request | Report submitted for publication; release archived with DOI; consultation requested |

**Targets for M3.** The baselines come from the published models on the Manchester and OhioT1DM
cohorts (v5.1.0 evaluation).

| ID | Target | Baseline (published models) |
|---|---|---|
| T1 | `FullCore` insulin response correctly signed in at least 90% of participants | 92% (Manchester), 100% (Ohio) |
| T2 | `FullCore` rollout RMSE at 30 minutes no worse than persistence | 28.2 versus 25.1 mg/dL (Manchester), 33.7 versus 24.1 mg/dL (Ohio) |
| T3 | Median insulin effect at least 50% of the 1800-rule expectation | 28% (Ohio, `FullCore`) |
| T4 | Coverage of 90% calibrated intervals between 85% and 95% at every horizon, with a narrower interval than the current one at 30 minutes | Coverage 85-94%; width 64-102 mg/dL at 30 minutes |
| T5 | Sensitivity for glucose below 70 mg/dL at 30 minutes no worse than persistence | 0.1-0.3 (neural) versus 0.5-0.6 (persistence) |

Hence, each milestone ends with a check that can be answered with yes or no. A target that is not met
is reported as such, together with the reason found.

---

## References

- Battelino T, Danne T, Bergenstal RM, et al. Clinical targets for continuous glucose monitoring
  data interpretation: recommendations from the International Consensus on Time in Range.
  *Diabetes Care* 2019;42(8):1593-1603.
- Clarke WL, Cox D, Gonder-Frederick LA, Carter W, Pohl SL. Evaluating clinical accuracy of systems
  for self-monitoring of blood glucose. *Diabetes Care* 1987;10(5):622-628.
- Klonoff DC, Wang J, Rodbard D, et al. A Glycemia Risk Index (GRI) of hypoglycemia and
  hyperglycemia for continuous glucose monitoring validated by clinician ratings. *J Diabetes Sci
  Technol* 2023;17(5):1226-1242.
- Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting
  clinical prediction models that use regression or machine learning methods. *BMJ*
  2024;385:e078378.
- Ibrahim A, Banjar A, Harper S, Alarood A, Alsolami E. Forecasting accuracy is not enough:
  safety-oriented evaluation of neural digital twins prior to in-silico insulin and carbohydrate
  intervention in type 1 diabetes. *Front Endocrinol* 2026;17:1958918.
  doi:10.3389/fendo.2026.1958918.
